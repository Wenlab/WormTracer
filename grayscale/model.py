"""Differentiable textured tube renderer and timestamped adaptive appearance model.

Angles, translation and length are optimized, rather than learned network weights.
Rendering is evaluated at sampled *image pixels*, not just along the candidate line.
That prevents an optimizer from lowering error by sampling empty background.
"""
from dataclasses import dataclass
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def resample(points, n=100):
    points = np.asarray(points, dtype=np.float32)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if arc[-1] < 1e-4:
        raise ValueError('Degenerate centerline')
    return np.stack([np.interp(np.linspace(0, arc[-1], n), arc, points[:, k])
                     for k in range(2)], axis=-1).astype(np.float32)


def normals(points):
    tangent = np.gradient(points, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-6)
    return np.stack([-tangent[:, 1], tangent[:, 0]], axis=-1)


def straighten(image, points, radii, width=49, extent=1.6):
    """Head-to-tail rows; columns follow the signed left normal, with no reflection."""
    uu = np.linspace(-extent, extent, width)
    coords = points[:, None] + normals(points)[:, None] * radii[:, None, None] * uu[None, :, None]
    strip = cv2.remap(image.astype(np.float32) / 255, coords[..., 0].astype(np.float32),
                      coords[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT)
    return strip, coords


@dataclass
class AdaptiveTemplate:
    alpha: float = .03
    image: np.ndarray | None = None
    updates: int = 0
    last_frame: int = -1

    def snapshot(self):
        return None if self.image is None else self.image.copy()

    def update(self, strip, frame, reliable):
        if not reliable:
            return False
        if frame <= self.last_frame:
            raise ValueError('Template updates must be strictly chronological')
        strip = np.asarray(strip, np.float32)
        if not np.isfinite(strip).all():
            raise ValueError('Non-finite template')
        if self.image is None:
            self.image = strip.copy()
        else:
            # Robust EMA; exposure changes cannot overwrite a template in one frame.
            rate = max(self.alpha, 1 / (self.updates + 1))
            delta = np.clip(strip - self.image, -.20, .20)
            self.image += rate * delta
        self.updates += 1
        self.last_frame = frame
        return True


class Pose(nn.Module):
    def __init__(self, points, active):
        super().__init__()
        points = torch.as_tensor(points, dtype=torch.float32)
        self.register_buffer('initial', points)
        self.register_buffer('active', torch.as_tensor(active, dtype=torch.float32)[:, None])
        diff = points[:, 1:] - points[:, :-1]
        theta = torch.atan2(diff[..., 1], diff[..., 0]).cpu().numpy()
        theta = np.unwrap(np.unwrap(theta, axis=1), axis=0)
        self.register_buffer('theta0', torch.as_tensor(theta.copy(), dtype=torch.float32))
        self.register_buffer('length0', torch.linalg.vector_norm(diff, dim=-1).mean(-1, keepdim=True))
        self.register_buffer('center0', points.mean(1))
        self.angle_delta = nn.Parameter(torch.zeros_like(self.theta0))
        self.center_delta = nn.Parameter(torch.zeros_like(self.center0))
        self.log_length = nn.Parameter(torch.zeros_like(self.length0))

    def forward(self):
        theta = self.theta0 + self.angle_delta * self.active
        length = self.length0 * torch.exp(.12 * torch.tanh(self.log_length) * self.active)
        steps = length[..., None] * torch.stack([torch.cos(theta), torch.sin(theta)], -1)
        points = F.pad(steps.cumsum(1), (0, 0, 1, 0))
        points = points - points.mean(1, keepdim=True) + (self.center0 + self.center_delta * self.active)[:, None]
        # Reliable binary solutions are held exactly fixed.
        points = points * self.active[..., None] + self.initial * (1 - self.active[..., None])
        return points, theta, length


def render_pixels(points, pixels, textures, radii, background, extent=1.6,
                  overlap=True, longitudinal_texture=True):
    """Pull back a strip to image pixels using nearest segment coordinates.

Self-contact: approximate the visible signal by the brighter of two nonlocal
branches (opaque/bright-envelope approximation, not a recovered 3-D ordering).
"""
    a = points[:, :-1]
    v = points[:, 1:] - a
    vv = (v * v).sum(-1).clamp_min(1e-6)
    delta = pixels[:, None] - a[:, :, None]
    projection = (delta * v[:, :, None]).sum(-1) / vv[:, :, None]
    fraction = projection.clamp(0, 1)
    offset = delta - fraction[..., None] * v[:, :, None]
    dist2 = offset.square().sum(-1)
    closest = dist2.argmin(1)
    if not longitudinal_texture:
        textures = textures.mean(-2, keepdim=True).expand_as(textures)

    def branch(index):
        frac = fraction.gather(1, index[:, None]).squeeze(1)
        va = v.gather(1, index[..., None].expand(-1, -1, 2))
        origin = a.gather(1, index[..., None].expand(-1, -1, 2))
        near = origin + va * frac[..., None]
        signed = ((pixels - near) * torch.stack([-va[..., 1], va[..., 0]], -1)).sum(-1)
        signed = signed / torch.linalg.vector_norm(va, dim=-1).clamp_min(1e-5)
        n = points.shape[1]
        s = (index.float() + frac) / (n - 1)
        rr = radii[index] * (1-frac) + radii[(index+1).clamp_max(n-1)] * frac
        u = signed / rr.clamp_min(1.5)
        grid = torch.stack([u / extent, 2*s-1], -1)[:, None]
        value = F.grid_sample(textures, grid, align_corners=True, padding_mode='border').squeeze(1).squeeze(1)
        # Finite tube, with a soft boundary and finite end caps.
        d = (dist2.gather(1, index[:, None]).squeeze(1)+1e-6).sqrt()
        coverage = torch.sigmoid((extent * rr - d) * 1.8)
        silhouette = torch.sigmoid((rr-d)*1.8)
        return value, coverage, silhouette

    value, coverage, silhouette = branch(closest)
    result = background + coverage * (value - background)
    if overlap:
        ids = torch.arange(a.shape[1], device=points.device)[None, :, None]
        excluded = (ids - closest[:, None]).abs() < 12
        second = dist2.masked_fill(excluded, 1e10).argmin(1)
        other, alpha2, silhouette2 = branch(second)
        signal1 = coverage * (value - background)
        signal2 = alpha2 * (other - background)
        # Sobel/background-subtracted images are nonnegative; raw uses explicit B.
        result = background + torch.maximum(signal1, signal2)
        coverage = torch.maximum(coverage, alpha2)
        silhouette = torch.maximum(silhouette,silhouette2)
    return result.clamp(0, 1), silhouette


def fit_block(initial, reliable, pixels, observed, textures, radii, backgrounds,
              neck_fraction, image_center, steps=120, lr=.025, device='cuda',
              longitudinal_texture=True, binary_observed=None, saturated=None):
    """Joint offline fit. Template snapshots are supplied, never fitted here."""
    active = ~np.asarray(reliable, bool)
    if not active.any():
        return initial.copy(), dict(iterations=0,initial_loss=0.,final_loss=0.,seconds_per_iteration=None)
    pose = Pose(initial, active).to(device)
    tensor = lambda z: torch.as_tensor(z, dtype=torch.float32, device=device)
    pix, obs, tex, bg = map(tensor, [pixels, observed, textures[:, None], backgrounds])
    rad = tensor(radii)
    silhouette_target = None if binary_observed is None else tensor(binary_observed)
    weight = torch.ones_like(obs) if saturated is None else 1-.75*tensor(saturated)
    active_index=torch.where(torch.as_tensor(active,device=device))[0]
    center = tensor(image_center)
    optimizer = torch.optim.Adam(pose.parameters(), lr=lr)
    active_t = tensor(active)[:, None]
    body_length = float(np.median(np.linalg.norm(np.diff(initial, axis=1), axis=-1).sum(1)))
    neck_idx = int(round(neck_fraction * (initial.shape[1]-1)))
    records = []
    best_value = float('inf'); best_points = None
    for iteration in range(steps):
        optimizer.zero_grad(set_to_none=True)
        points, theta, length = pose()
        prediction, silhouette = render_pixels(points[active_index], pix[active_index], tex[active_index], rad, bg[active_index],
                                        longitudinal_texture=longitudinal_texture)
        # Robust grayscale reconstruction reduces sensitivity to occlusion and saturation.
        per_pixel = F.smooth_l1_loss(prediction, obs[active_index], beta=.06, reduction='none')
        image_loss = (per_pixel * weight[active_index]).sum() / weight[active_index].sum().clamp_min(1)
        mask_loss = (silhouette-silhouette_target[active_index]).square().mean() if silhouette_target is not None else image_loss*0
        # Preserve body shape, not camera-dependent global position, across adjacent frames.
        temporal = (theta[1:] - theta[:-1]).square().mean() if len(initial)>1 else theta.sum()*0
        smooth = (theta[:, 1:] - theta[:, :-1]).square().mean()
        length_change = ((length[1:] - length[:-1]) / pose.length0.mean()).square().mean() if len(initial)>1 else length.sum()*0
        anchor = (points - pose.initial).square().mean() / body_length**2
        neck = (points[:, neck_idx] - center).square().sum(-1).mean() / body_length**2
        # A weak prior retains binary initialization when image evidence is uninformative.
        loss = image_loss + .015*mask_loss + .018*temporal + .012*smooth + .08*length_change + .12*anchor + .003*neck
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite grayscale objective')
        value = float(loss.detach())
        if value < best_value:
            best_value = value
            best_points = points.detach().cpu().numpy().copy()
        records.append(value)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pose.parameters(), 2.)
        optimizer.step()
        if iteration > 49 and len(records)>25 and abs(np.mean(records[-10:])-np.mean(records[-25:-15])) < 1e-6:
            break
    return best_points, dict(iterations=len(records), initial_loss=records[0],
                             final_loss=best_value, seconds_per_iteration=None)
