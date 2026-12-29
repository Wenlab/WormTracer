"""Single-frame pilot of WormTracer spatial regularization on IRAnalyze points."""

import numpy as np
from scipy.optimize import least_squares

from .tracing import wt


def smooth_ir(points, strength=256.0):
    """Fit 99 equal segments to one oriented IR line, fixing the head and tail.

    Minimize mean squared distance in original TIFF pixels plus strength times
    WormTracer's mean squared weighted angle change in radians. The coordinate
    loss has a different scale from the rendered-image loss used by train3.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (100, 2) or not np.isfinite(points).all():
        raise ValueError("Expected 100 finite (x, y) samples")
    target = points[:, 0] + 1j * points[:, 1]
    chord = target[-1] - target[0]
    if abs(chord) < 1e-6 or (np.abs(np.diff(target)) < 1e-6).any():
        raise ValueError("Coincident endpoints or zero-length segments")
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("Expected a positive spatial penalty")

    theta = wt.make_theta_from_xy(points[None, :, 0], points[None, :, 1])[0]
    weights = wt.body_axis_function(body_ratio=90, plot_n=len(points), base=0.3)
    weights = weights[0].numpy().astype(np.float64)

    distance_scale = 1 / np.sqrt(len(target))
    bend_scale = np.sqrt(strength / len(weights)) * weights

    def reconstruct(angles):
        # The first segment defines the local x axis. Complex multiplication
        # rotates and scales the whole chain to match the measured end-to-end vector.
        path = np.empty(len(target), dtype=complex)
        path[0] = 0
        path[1:] = np.cumsum(np.exp(1j * angles))
        return target[0] + chord * (path / path[-1])

    def residual(relative_angles):
        angles = np.r_[0., relative_angles]
        offset = distance_scale * (reconstruct(angles) - target)
        return np.concatenate((offset.real, offset.imag, bend_scale * np.diff(angles)))

    fit = least_squares(residual, theta[1:] - theta[0], method="lm", ftol=1e-10)
    if not fit.success:
        raise RuntimeError(fit.message)
    chain = reconstruct(np.r_[0., fit.x])
    chain[[0, -1]] = target[[0, -1]]
    return np.column_stack((chain.real, chain.imag))
