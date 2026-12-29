"""Causal tracking for a single stage-centered worm in an IR image stream."""

from dataclasses import dataclass
import sys

import cv2
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter1d
from scipy.sparse.csgraph import dijkstra
from skan import Skeleton
from skimage.morphology import skeletonize

from offline.ir_pass import IR_ROOT, N_POINTS, retry_mask, sample_line
from .fit import fit, score_pose

if str(IR_ROOT) not in sys.path:
    sys.path.insert(0, str(IR_ROOT))
from ir_analysis.algorithm import preprocess_frame
from ir_analysis.geometry_utils import create_gaussian_kernel
from ir_analysis.spatial_smoothing import smooth_centerline


_KERNEL = create_gaussian_kernel(3.).astype(float)
_KERNEL /= _KERNEL.sum()
_PAD = 16


@dataclass(frozen=True)
class Result:
    points: np.ndarray  # (100, 2), original pixels, head first
    source: str
    coverage: float
    review: bool


def _skeleton_path(contour, shape, center, prior_tips):
    """Trace a long path, penalizing jumps to a spur when several tips exist."""
    smooth = convolve1d(contour[:, 0].astype(float), _KERNEL, axis=0, mode="nearest")
    filled = np.zeros(shape, np.uint8)
    cv2.fillPoly(filled, [np.rint(smooth).astype(np.int32)], 1)
    thin = skeletonize(filled > 0)
    if thin.sum() < 3:
        return None
    try:
        skel = Skeleton(thin, keep_images=False)
    except (ValueError, IndexError):
        return None
    ends = np.flatnonzero(skel.degrees == 1)
    if len(ends) < 2 or len(ends) > 12:
        return None
    if skel.n_paths == 1:
        return skel.path_coordinates(0)[:, ::-1]
    distances, parents = dijkstra(skel.graph, indices=ends, return_predecessors=True)
    pairs = distances[:, ends]
    pairs[~np.isfinite(pairs)] = -np.inf
    if len(ends) > 2:
        tips = skel.coordinates[ends, ::-1]
        # A neighboring animal or debris may add a long spur. At least
        # one tip should be near the tracked neck on this microscope.
        distance = np.linalg.norm(tips - center, axis=1)
        nearer = np.minimum(distance[:, None], distance[None, :])
        pairs -= 1.25 * np.clip(nearer - 28., 0., 36.)
        if prior_tips is not None:
            motion = np.linalg.norm(tips[:, None] - prior_tips, axis=2)
            cost = motion[:, 0, None] + motion[None, :, 1]
            # Bound hysteresis so the next clear observation can win.
            pairs -= .4 * np.minimum(np.minimum(cost, cost.T), 25.)
        np.fill_diagonal(pairs, -np.inf)
    row, col = np.unravel_index(pairs.argmax(), pairs.shape)
    if row == col or not np.isfinite(pairs[row, col]):
        return None
    path = [ends[col]]
    while path[-1] != ends[row]:
        path.append(parents[row, path[-1]])
    return skel.coordinates[path, ::-1]


def _body(binary):
    """Isolate the largest component, keeping holes and its full-frame origin."""
    count, labels, boxes, centers = cv2.connectedComponentsWithStats(binary)
    if count < 2:
        return None
    idx = 1 + boxes[1:, cv2.CC_STAT_AREA].argmax()
    x, y, w, h, area = boxes[idx]
    origin = np.array([x, y]) - _PAD
    mask = np.pad((labels[y:y+h, x:x+w] == idx).astype(np.uint8), _PAD)
    return mask, origin, centers[idx], int(area)


def _coverage(mask, line):
    x, y = np.rint(line).astype(int).T
    inside = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    return float(mask[y[inside], x[inside]].sum() / N_POINTS)


def _length(line):
    return np.linalg.norm(np.diff(line, axis=0), axis=1).sum()


def _ir_seed(mask, center, prior_tips, area, typical_length, typical_area):
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if any(cv2.contourArea(c) >= 8 for c, h in zip(contours, hierarchy[0]) if h[3] >= 0):
        return None
    if typical_area and area < .84 * typical_area:
        return None
    contour = max(contours, key=cv2.contourArea)
    path = _skeleton_path(contour, mask.shape, center, prior_tips)
    if path is None or len(path) < 3:
        return None
    raw_line = sample_line(path)
    size = _length(raw_line)
    if not np.isfinite(size) or area >= .14 * size**2:
        return None
    if typical_length and not .85 * typical_length < size < 1.3 * typical_length:
        return None
    candidate = smooth_centerline(raw_line)
    if typical_length and _length(candidate) < .84 * typical_length:
        return None
    return candidate


def _loop_seed(mask, center):
    """Trace through a self-contact on cold start, following the smoothest long trail."""
    try:
        skel = Skeleton(skeletonize(mask > 0), keep_images=False)
    except (ValueError, IndexError):
        return None
    if skel.n_paths > 10:
        return None
    edges = {}
    for i in range(skel.n_paths):
        path = skel.path_coordinates(i)[:, ::-1]
        for oriented in (path, path[::-1]):
            edges.setdefault(tuple(oriented[0]), []).append((i, oriented))
    # Each skeletal edge is available once. A loop can be traced in either
    # direction. Prefer tangent continuity through the junction.
    starts = [node for node in edges if len(edges[node]) == 1]
    best = None
    best_cost = float("inf")
    budget = 128
    for node in starts:
        stack = [(node, [], set())]
        while stack:
            if budget == 0:
                return None
            budget -= 1
            node, path, used = stack.pop()
            options = [(i, xy) for i, xy in edges[node] if i not in used]
            if options:
                for i, xy in options:
                    stack.append((tuple(xy[-1]), path + [xy[:-1]], used | {i}))
                continue
            line = sample_line(np.vstack([*path, node]))
            if not np.isfinite(line).all():
                continue
            line = gaussian_filter1d(line.astype(float), 1.6, axis=0, mode="nearest")
            step = np.diff(line, axis=0)
            turns = np.diff(np.unwrap(np.arctan2(step[:, 1], step[:, 0])))
            cost = 28 * np.sum(turns**2) - _length(line)
            if cost < best_cost:
                best, best_cost = line, cost
    if best is None or mask.sum() > .15 * _length(best)**2:
        return None
    neck = np.linalg.norm(best[[13, -14]] - center, axis=1)
    return best[::-1].copy() if neck[1] < neck[0] else best


def _shifted(line):
    """Advance a tip past the other one, or extrapolate along its tangent."""
    direction = (line[0] - line[5]) / 5
    gap = line[-1] - line[0]
    distance = np.linalg.norm(gap)
    count = 7
    if 13 < distance < 44 and gap @ direction > .5 * distance * np.linalg.norm(direction):
        # When the tips overlap, the visible continuation of the head may
        # still be assigned to the old tail (and conversely).
        count = min(15, max(count, round(distance * (N_POINTS - 1) / _length(line))))
        direction = gap / count
    extra = line[0] + np.arange(count, 0, -1)[:, None] * direction
    return sample_line(np.vstack([extra, line[:-count]])).astype(float)


def _uncovered_tip(mask, line, length, radius):
    """Find a protruding tip missed by the fit after contact with the body."""
    canvas = np.ones_like(mask)
    cv2.polylines(canvas, [np.rint(line).astype(np.int32)], False, 0)
    distance = cv2.distanceTransform(canvas, cv2.DIST_L2, 5)
    _, gap, _, tip = cv2.minMaxLoc(distance, mask=mask)
    if gap < 1.5 * radius:
        return None
    ends = np.linalg.norm(line[[0, -1]] - tip, axis=1)
    if min(ends) > .25 * length:
        return None
    # Reconnect the last part of the nearer end, leaving the loop intact.
    head = ends[0] < ends[1]
    ordered = line[::-1] if head else line
    start = sample_line(np.vstack((ordered[:-10], tip))).astype(float)
    return start[::-1] if head else start


def _recover(mask, prior, shift, length, radius, center):
    first, state = fit(mask, prior, shift, length, radius, center)
    span = np.linalg.norm(first[0] - first[-1])
    alternatives = []
    if span < .26 * length:
        # The tips can pass one another while the silhouette barely changes.
        alternatives.extend((_shifted(first), _shifted(first[::-1])[::-1]))
    tip = _uncovered_tip(mask, first, length, radius)
    if tip is not None:
        alternatives.append(tip)
    if not alternatives:
        # In a tight coil an endpoint can be hidden inside the silhouette.
        return first, span < .4 * length

    line = first
    score = score_pose(mask, first, state, length, center)
    for start in alternatives:
        other, state = fit(mask, start, 0., length, radius, center)
        cost = score_pose(mask, other, state, length, center)
        displacement = np.linalg.norm(other - first, axis=1).mean()
        cost += 4 + .035 * displacement**2
        if cost < score:
            line, score = other, cost
    return line, True


def _orient(line, previous, center, *, tracked=False):
    # WT flip_check compares the two whole-body correspondences. On this
    # stage the head stays near the center when the worm stretches out.
    endpoints = line[[0, -1]]
    distance = np.linalg.norm(endpoints - center, axis=1)
    span = np.linalg.norm(endpoints[0] - endpoints[1])
    if span >= .5 * _length(line):
        flip = distance[1] < distance[0]
    elif tracked:
        # The fitter moves the two ends of an ordered pose continuously.
        return line
    elif previous is None:
        neck = np.linalg.norm(line[[13, -14]] - center, axis=1)
        flip = neck[1] < neck[0]
    else:
        flip = np.sum((previous - line[::-1])**2) < np.sum((previous - line)**2)
        neck = np.linalg.norm(line[[13, -14]] - center, axis=1)
        if abs(neck[0] - neck[1]) > 18 and min(neck) < 12:
            flip = neck[1] < neck[0]
    return line[::-1].copy() if flip else line


class OnlineTracker:
    """One instance per recording. Call update once per arriving gray frame."""

    def __init__(self, threshold=5, min_pixels=500, *, fit_all=True):
        self.threshold = threshold
        self.min_pixels = min_pixels
        self.fit_all = fit_all
        self.reset()

    @staticmethod
    def warmup():
        """Prime skeleton and disk kernels on synthetic data, outside any stream."""
        tracker = OnlineTracker()
        image = np.zeros((160, 256), np.uint8)
        cv2.line(image, (110, 80), (235, 80), 190, 10)
        tracker.update(image)
        cv2.circle(image, (165, 80), 2, 0, -1)
        tracker.update_mask(image)

    def reset(self):
        self.previous = None
        self.centroid = None
        self.shape = None
        self.length = None
        self.area = None
        self.misses = 0

    def _missing(self):
        self.misses += 1
        if self.misses >= 3:
            self.previous = self.centroid = None
        return Result(np.full((N_POINTS, 2), np.nan, np.float32), "missing", 0., True)

    def update(self, raw):
        if raw.ndim != 2 or raw.dtype != np.uint8 or not raw.size:
            raise ValueError("Expected a nonempty uint8 grayscale image")
        binary = preprocess_frame(raw, self.threshold, [])["binary"]
        return self._track(binary, raw)

    def update_mask(self, binary):
        """Alternative input for callers that already have an IR foreground."""
        if binary.ndim != 2 or not binary.size or binary.dtype not in (np.uint8, np.bool_):
            raise ValueError("Expected a nonempty uint8 or bool foreground mask")
        return self._track(binary.astype(np.uint8, copy=False), None)

    def _foreground(self, binary, raw):
        """Retry top-hat segmentation when broad folds lose foreground."""
        body = _body(binary)
        minimum = .83 * self.area if self.area else self.min_pixels
        if raw is not None and (body is None or body[-1] < minimum):
            original = np.zeros(binary.shape, np.uint8)
            lost = body is None or body[-1] < self.min_pixels
            if not lost:
                mask, origin, _, _ = body
                x, y = origin + _PAD
                patch = mask[_PAD:-_PAD, _PAD:-_PAD]
                original[y:y+len(patch), x:x+patch.shape[1]] = patch
            recovered = retry_mask(raw, original, lost, minimum, self.threshold, preprocess_frame)
            if recovered is not original:
                body = _body(recovered.astype(np.uint8))
        return body

    def _track(self, binary, raw):
        if self.shape != binary.shape:
            self.reset()
            self.shape = binary.shape
        if binary.size < self.min_pixels or min(binary.shape) < 3:
            return self._missing()
        body = self._foreground(binary, raw)
        if body is None or not self.min_pixels <= body[-1] < .65 * binary.size:
            return self._missing()
        center = np.array(self.shape[::-1]) / 2
        mask, origin, centroid, area = body
        local_center = center - origin
        prior_tips = None
        if self.previous is not None:
            shift = centroid - self.centroid
            if np.linalg.norm(shift) > .25 * self.length:
                shift = np.zeros(2)
            prior_tips = self.previous[[0, -1]] - origin + shift
        candidate = _ir_seed(mask, local_center, prior_tips, area, self.length, self.area)
        cold = candidate is None and self.previous is None
        ambiguous = False
        observation = None
        if candidate is not None:
            line = _orient(candidate + origin, self.previous, center) - origin
            observation = _length(line)
            source = "IR"
            if self.fit_all:
                length = self.length or observation
                radius = (self.area or area) / (1.6 * length)
                line, _ = fit(mask, line, 0., length, radius, local_center, iterations=4)
                source = "WT-refine"
        elif self.previous is not None:
            radius = self.area / (1.6 * self.length)
            line, ambiguous = _recover(mask, self.previous - origin, shift, self.length,
                                       radius, local_center)
            source = "WT"
        else:
            seed = _loop_seed(mask, local_center)
            if seed is None:
                return self._missing()
            length = self.length or _length(seed)
            line, _ = fit(mask, seed, 0., length, area / (1.6 * length), local_center)
            source = "WT"

        if not np.isfinite(line).all():
            return self._missing()
        covered = _coverage(mask, line)
        if covered < .55:
            return self._missing()
        points = line + origin
        if source != "IR":
            points = _orient(points, self.previous, center, tracked=True)
        edge = (points.min() < 2 or (points >= np.array(self.shape[::-1]) - 2).any())
        jump = self.previous is not None and np.linalg.norm(points - self.previous, axis=1).mean() > 10
        neck = np.linalg.norm(points[[13, -14]] - center, axis=1)
        review = bool(cold or ambiguous or covered < .9 or edge or jump or neck[0] > neck[1] + 16)
        if self.length is None:
            self.length = _length(points) / 1.04 if cold else observation
            self.area = float(area)
        elif candidate is not None and not review:
            self.length += .025 * (observation - self.length)
            self.area += .025 * (area - self.area)
        self.previous = points
        self.centroid = centroid
        self.misses = 0
        return Result(points.astype(np.float32), source, covered, review)
