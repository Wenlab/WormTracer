"""Fit only failed IR frames with the binary model from WormTracer 19.5."""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "WormTracer19_5"))
from WormTracer import functions as wt

SCALE = 0.5
MAX_BLOCK = 144
MAX_PIXELS = 1_200_000  # WT broadcasts every pixel over 99 body segments.


def runs(mask):
    """Half-open spans of consecutive True values."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def length(points):
    return np.linalg.norm(np.diff(points, axis=1), axis=2).sum(axis=1)


def align(points):
    """Apply WormTracer's neighboring whole-line MSE rule on a copy."""
    x, y = wt.flip_check(points[:, :, 0].copy(), points[:, :, 1].copy())
    return np.stack((x, y), axis=2)


@dataclass
class Reference:
    reliable: np.ndarray
    length: float
    radius: float

    @classmethod
    def from_ir(cls, data):
        lengths = length(data["ir"])
        complete = (data["reason"] == "") & (data["status"] == "normal") & ~data["edge"]
        if not complete.any():
            return cls(np.array([], dtype=int), np.nan, np.nan)
        typical = np.median(lengths[complete])
        good = complete & (lengths >= 0.8 * typical) & (lengths <= 1.2 * typical)
        # Area / arc length gives mean width. The WT taper reduces mean radius
        # to about 80% of its mid-body value.
        radius = np.median(data["pixels"][good] / lengths[good]) / 1.6
        return cls(np.flatnonzero(good), float(typical), float(radius))

    def neighbors(self, start, end):
        left = self.reliable.searchsorted(start)
        right = self.reliable.searchsorted(end)
        return (int(self.reliable[left - 1]) if left else None,
                int(self.reliable[right]) if right < len(self.reliable) else None)


def crop_masks(packed, shape):
    """Center each ROI separately. Translation has no effect on WT angle continuity."""
    height, width = shape
    masks = np.unpackbits(packed, axis=1, count=height * width).reshape(-1, height, width)
    small = masks[:, ::2, ::2]
    boxes = []
    for mask in small:
        y, x = np.nonzero(mask)
        if not len(x):
            raise ValueError("Empty WT foreground")
        boxes.append((x.min(), y.min(), x.max() + 1, y.max() + 1))
    boxes = np.asarray(boxes)
    sizes = boxes[:, 2:] - boxes[:, :2]
    w, h = sizes.max(axis=0) + 16
    origin = boxes[:, :2] - ([w, h] - sizes) // 2
    images = np.zeros((len(small), h, w), np.uint8)
    for i, (x, y) in enumerate(origin):
        x0, y0 = max(0, x), max(0, y)
        patch = small[i, y0:y + h, x0:x + w]
        images[i, y0-y:y0-y+len(patch), x0-x:x0-x+patch.shape[1]] = patch
    return images * 255, origin


def optimize(images, theta, unit, fixed, radius, device, *, anneal, epochs, center_hints=None):
    """Keep IR context fixed through both phases of upstream train3."""
    frames, segments = theta.shape
    params = dict(plot_n=segments + 1, body_ratio=90, continuity_loss_weight=10000,
                  smoothness_loss_weight=50000, length_loss_weight=50, center_loss_weight=50,
                  speed=0.3, epoch_plus=epochs, ShowProgress=False, SaveProgress=False,
                  show_progress_freq=200, save_progress_freq=100, use_area=(0, frames - 1),
                  init_alpha=torch.tensor(radius, dtype=torch.float32),
                  init_gamma=torch.tensor(0.), init_delta=torch.tensor(0.), id=0)
    cx, cy = wt.set_init_xy(images)
    if center_hints:
        for index, xy in center_hints.items():
            cx[index], cy[index] = float(xy[0]), float(xy[1])
    center = torch.stack((cx, cy), dim=1)
    for index, xy in fixed.items():
        center[index] = torch.as_tensor(xy)
    info = {"image_shape": images.shape, "device": device}
    model = wt.Model(center[:, 0].clone(), center[:, 1].clone(),
                     torch.tensor(theta, dtype=torch.float32),
                     torch.tensor(unit, dtype=torch.float32), info, params).to(device)
    # Only the rows representing failed frames may move. Do not feed an
    # optimized pose back as a reliable IR observation.
    movable = torch.ones(frames, device=device)
    movable[list(fixed)] = 0
    for parameter in (model.cx, model.cy, model.unitLength):
        parameter.register_hook(lambda grad: grad * movable)
    model.theta.register_hook(lambda grad: grad * movable[:, None])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    losses = wt.train3(model, images, optimizer, params, device, [cx, cy, float(np.median(unit))],
                       "", "", is_nont=anneal)
    angles, steps, x, y = [v.detach().cpu().numpy() for v in
                           (model.theta, model.unitLength, model.cx, model.cy)]
    xy = np.stack(wt.make_plot(angles, steps[:, None], x, y), axis=2)
    return xy, angles, steps, losses


def trace_span(data, reference, start, end, device, *, alternate=False):
    """Fit a single gap using one or both flanking, reliable IR centerlines."""
    left, right = reference.neighbors(start, end)
    anchors = [i for i in (left, right) if i is not None]
    if not anchors:
        raise ValueError("No reliable IR centerline")
    line = align(data["ir"][anchors]) * SCALE
    smooth = gaussian_filter1d(line, 1.5, axis=1, mode="nearest")
    theta = wt.make_theta_from_xy(smooth[:, :, 0], smooth[:, :, 1])
    # Keep one real context frame at each available end, including at session edges.
    indices = np.arange(start, end)
    if left is not None:
        indices = np.r_[left, indices]
    if right is not None:
        indices = np.r_[indices, right]
    images, origin = crop_masks(data["masks"][indices], data["shape"])
    anchor_rows = [0 if i == left else len(indices) - 1 for i in anchors]
    fixed = {row: xy.mean(axis=0) - origin[row] for row, xy in zip(anchor_rows, line)}
    steps = np.full(len(indices), reference.length * SCALE / (line.shape[1] - 1))
    steps[anchor_rows] = length(line) / (line.shape[1] - 1)
    radius = reference.radius * SCALE

    # As in WT's complex-posture pass, interpolate unwrapped angles, then
    # compare the two possible end orientations for long, two-sided gaps.
    count = len(indices)
    block_size = min(MAX_BLOCK, MAX_PIXELS // np.prod(images.shape[1:]) - 16)
    if block_size < 3:
        raise ValueError(f"WT crop is too large: {images.shape[1:]}")
    coarse_n = min(block_size, count if count <= 48 else (count + 2) // 3 + 1)
    samples = np.linspace(0, count - 1, coarse_n).round().astype(int)
    coarse_fixed = {0 if row == 0 else coarse_n - 1: xy for row, xy in fixed.items()}
    center_hints = {}
    if len(anchors) == 2 and right - left < 48:
        # Brief saturation can hide one end and move the visible centroid by
        # half a body length. Initialize those centers from the two IR poses.
        area = np.count_nonzero(images[samples], axis=(1, 2))
        low = area < .75 * area[[0, -1]].mean()
        for row in np.flatnonzero(low):
            i = samples[row]
            fraction = (indices[i] - left) / (right - left)
            center = (1 - fraction) * line[0].mean(axis=0) + fraction * line[1].mean(axis=0)
            center_hints[row] = center - origin[i]
    seeds = data["seeds"][indices].copy()
    seed_lengths = length(seeds)
    recovered = (seed_lengths >= .8 * reference.length) & (seed_lengths <= 1.2 * reference.length)
    if recovered.any():
        # A new IR detection can restart tracking inside a long object loss.
        # It only seeds WT: every such row remains free during fitting.
        seeds[anchor_rows] = data["ir"][anchors]
        recovered[anchor_rows] = True
        poses = gaussian_filter1d(align(seeds[recovered]), 1.5, axis=1, mode="nearest")
        angles = wt.make_theta_from_xy(poses[:, :, 0], poses[:, :, 1])
        interpolation = interp1d(np.flatnonzero(recovered), angles, axis=0,
                                 bounds_error=False, fill_value=(angles[0], angles[-1]))
        candidates = [interpolation(samples)]
    else:
        ends = wt.make_thetaCand(theta)[int(alternate)] if len(anchors) == 2 else [theta[0]]
        if count <= 20:
            ends = ends[:1]
        candidates = [np.linspace(theta[0], last, coarse_n) for last in ends]
    best = None
    for initial in candidates:
        fit = optimize(images[samples], initial, steps[samples], coarse_fixed, radius, device,
                       anneal=True, epochs=160 if count > 20 else 65, center_hints=center_hints)
        if best is None or wt.loss_compair([best[3], fit[3]]):
            best = fit
    xy, angles, units, _ = best
    if coarse_n < count:
        # Interpolation only initializes dense fitting. Every output frame has
        # its own IR mask in the final objective. Overlap avoids edge artifacts.
        grid = np.arange(count)
        angles = interp1d(samples, angles, axis=0)(grid)
        if recovered.any():
            # Preserve rapid tail bends that occurred between coarse samples.
            angles[recovered] = interpolation(grid[recovered])
        units = np.interp(grid, samples, units)
        xy = np.empty((count, line.shape[1], 2), np.float32)
        for first in range(0, count, block_size):
            stop = min(count, first + block_size)
            lo, hi = max(0, first - 8), min(count, stop + 8)
            block_fixed = {i - lo: point for i, point in fixed.items() if lo <= i < hi}
            result = optimize(images[lo:hi], angles[lo:hi], units[lo:hi], block_fixed,
                              radius, device, anneal=False, epochs=45)
            xy[first:stop] = result[0][first-lo:stop-lo]
    xy = (xy + origin[:, None]) / SCALE
    return xy[(indices >= start) & (indices < end)].astype(np.float32)
