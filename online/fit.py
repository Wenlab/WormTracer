"""Single-frame WormTracer fit, in source pixels, with a fixed past pose.

The renderer uses the WT19.5 union of tapered disks at segment midpoints.
Each contributing pixel depends on just one winning disk. Accumulating its
2D translation and radius derivatives before applying the chain rule avoids
materializing a pixels x segments tensor or running autograd on every frame.
"""

import math

import numpy as np
from numba import njit
from scipy.linalg.lapack import dposv
from scipy.special import expit

from offline.ir_pass import N_POINTS

SEGMENTS = N_POINTS - 1
# WT worm_width_all with gamma = delta = 0, plus a fitted overall radius.
_AXIS = np.abs(np.linspace(-1., 1., SEGMENTS))
TAPER = np.sqrt(1.00001 - _AXIS**3 * (1 + 1.5 * (1 - _AXIS)))
# body_axis_function(body_ratio=90, base=0.3)
_POSITION = np.arange(SEGMENTS - 1) - (SEGMENTS - 2) / 2
_BEND = 100. * (.3 + .7 * (expit(45 + _POSITION) + expit(45 - _POSITION) - 1))**2
# State consists of head x,y, 99 segment angles, total length, mid-body radius.
_ANGLE = slice(2, -2)
_N = SEGMENTS + 4
_BENDS = np.diff(np.eye(SEGMENTS), axis=0)
_SPATIAL = (_BENDS.T * _BEND) @ _BENDS
_DOWNSTREAM = np.tril(np.ones((SEGMENTS, SEGMENTS))) - .5 * np.eye(SEGMENTS)


@njit(cache=True)
def _disk_terms(mask, centers, radius):
    """Normal equations for local (dx, dy, dr) of each disk.

    Use WT's half-resolution edge softness on the full pixel grid.
    Beyond +/- 6 pixels the sigmoid derivative is negligible.
    """
    height, width = mask.shape
    signed = np.full((height, width), -6.)
    owner = np.full((height, width), -1, np.int32)
    for i in range(SEGMENTS):
        x, y = centers[i]
        r = TAPER[i] * radius
        extent = r + 6.
        for v in range(max(0, int(y - extent)), min(height, int(y + extent) + 1)):
            dy2 = (v - y)**2
            for u in range(max(0, int(x - extent)), min(width, int(x + extent) + 1)):
                margin = r - math.sqrt((u - x)**2 + dy2)
                if margin > signed[v, u]:
                    signed[v, u] = margin
                    owner[v, u] = i

    hessian = np.zeros((SEGMENTS, 3, 3))
    gradient = np.zeros((SEGMENTS, 3))
    cost = 0.
    for v in range(height):
        for u in range(width):
            i = owner[v, u]
            s = signed[v, u]
            if i < 0 or s > 6.:
                cost += 1.2 if (i < 0) == (mask[v, u] > 0) else 0.
                continue
            p = 1. / (1. + math.exp(-s))
            error = 1.2 * p - .1 - mask[v, u]
            cost += error * error - .01
            rate = 1.2 * p * (1. - p)
            dist = max(TAPER[i] * radius - s, 1e-8)
            dx = (u - centers[i, 0]) / dist
            dy = (v - centers[i, 1]) / dist
            jac = (rate * dx, rate * dy, rate * TAPER[i])
            for a in range(3):
                gradient[i, a] += jac[a] * error
                for b in range(3):
                    hessian[i, a, b] += jac[a] * jac[b]
    return hessian, gradient, cost


def _points(state):
    angles = state[_ANGLE]
    steps = np.column_stack((np.cos(angles), np.sin(angles))) * (state[-2] / SEGMENTS)
    line = np.empty((N_POINTS, 2))
    line[0] = state[:2]
    line[1:] = line[0] + np.cumsum(steps, axis=0)
    return line


def _initial(line, radius):
    steps = np.diff(line, axis=0)
    angles = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
    length = np.hypot(steps[:, 0], steps[:, 1]).sum()
    return np.r_[line[0], angles, length, radius]


def _normal_equations(state, line, mask):
    centers = (line[1:] + line[:-1]) * .5
    blocks, grad, _ = _disk_terms(mask, centers, state[-1])
    # Rotating segment j moves its own midpoint by half, and all later
    # midpoints by the full perpendicular segment vector.
    steps = np.diff(line, axis=0)
    jac = np.zeros((SEGMENTS, 3, _N))
    jac[:, 0, 0] = jac[:, 1, 1] = 1.
    jac[:, 0, _ANGLE] = -_DOWNSTREAM * steps[:, 1]
    jac[:, 1, _ANGLE] = _DOWNSTREAM * steps[:, 0]
    jac[:, :2, -2] = (centers - state[:2]) / state[-2]
    jac[:, 2, -1] = 1.
    normal = jac.reshape(-1, _N).T @ (blocks @ jac).reshape(-1, _N)
    rhs = -np.einsum('ijk,ij->k', jac, grad)
    return normal, rhs


def fit(mask, seed, offset, length, radius, center, iterations=7):
    """Refine a skeleton or a translated past pose, in ROI coordinates."""
    prior = _initial(seed, radius)
    state = prior.copy()
    state[:2] += offset
    # Penalties in full pixel units. The weak length reference limits drift
    # during prolonged self-contact in addition to WT's frame-to-frame term.
    temporal = np.full(_N, 18.)
    temporal[:2] = 0.
    temporal[-2:] = 1.8, 5.
    target = prior.copy()
    target[-2] = .9 * prior[-2] + .1 * length * 1.025
    regularizer = np.diag(temporal)
    regularizer[_ANGLE, _ANGLE] += _SPATIAL
    regularizer.flat[::_N + 1] += .1
    for _ in range(iterations):
        line = _points(state)
        normal, rhs = _normal_equations(state, line, mask)
        normal += regularizer
        rhs -= temporal * (state - target)
        rhs[_ANGLE] -= np.einsum('ij,j->i', _SPATIAL, state[_ANGLE])
        # A weak stage prior acts at the anterior body, not on the tip,
        # which moves freely even while the stage holds the neck near center.
        neck = 14
        steps = np.diff(line[:neck + 1], axis=0)
        deriv = np.zeros((2, _N))
        deriv[:, :2] = np.eye(2)
        deriv[0, 2:neck+2] = -steps[:, 1]
        deriv[1, 2:neck+2] = steps[:, 0]
        deriv[:, -2] = (line[neck] - state[:2]) / state[-2]
        normal += .035 * deriv.T @ deriv
        rhs -= .035 * deriv.T @ (line[neck] - center)
        _, step, info = dposv(normal, rhs, lower=1, overwrite_a=1, overwrite_b=1)
        if info or not np.isfinite(step).all():
            break
        state += step * min(1., .3 / max(1e-8, np.max(np.abs(step[_ANGLE]))))
        state[-2] = np.clip(state[-2], .72 * length, 1.25 * length)
        state[-1] = np.clip(state[-1], .76 * radius, 1.2 * radius)
        if np.max(np.abs(step)) < .035:
            break
    return _points(state), state


def score_pose(mask, line, state, length, center):
    """Compare competing seeds independently of their initialization."""
    _, _, image_cost = _disk_terms(mask, (line[:-1] + line[1:]) / 2, state[-1])
    bend = (_BEND * np.diff(state[_ANGLE])**2).sum()
    # The stage lags during rapid turns. Limit its influence on tip assignment.
    neck_cost = min(18.**2, np.sum((line[14] - center)**2))
    length_cost = (state[-2] - 1.035 * length)**2
    return image_cost + bend + .12 * neck_cost + .09 * length_cost
