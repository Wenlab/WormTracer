"""Replay consecutive TIFFs one at a time and time the synchronous tracker."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from offline.ir_pass import N_POINTS, tiffs
from .tracker import OnlineTracker


def replay(paths, tracker):
    """Time from imread to returned result, excluding the storage of results."""
    count = len(paths)
    points = np.empty((count, N_POINTS, 2), np.float32)
    source = np.empty(count, dtype="U12")
    coverage = np.empty(count)
    review = np.empty(count, bool)
    read_ms = np.empty(count)
    compute_ms = np.empty(count)
    for i, path in enumerate(paths):
        start = perf_counter()
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise OSError(f"Cannot read {path}")
        decoded = perf_counter()
        result = tracker.update(image)
        done = perf_counter()
        read_ms[i] = (decoded - start) * 1000
        compute_ms[i] = (done - decoded) * 1000
        points[i] = result.points
        source[i] = result.source
        coverage[i] = result.coverage
        review[i] = result.review
    return dict(filenames=np.asarray([path.name for path in paths]), points=points,
                source=source, coverage=coverage, review=review, read_ms=read_ms,
                compute_ms=compute_ms)


def compare(points, reference):
    """Evaluate orientation-sensitive distance and best of the two directions."""
    if points.shape != reference.shape:
        raise ValueError("Mismatched centerline arrays")
    direct = np.linalg.norm(points - reference, axis=2).mean(axis=1)
    reverse = np.linalg.norm(points[:, ::-1] - reference, axis=2).mean(axis=1)
    return dict(direct_px=direct, shape_px=np.minimum(direct, reverse), reversed=reverse < direct)


def timings(ms):
    return dict(mean=float(ms.mean()), p95=float(np.percentile(ms, 95)),
                p99=float(np.percentile(ms, 99)), maximum=float(ms.max()),
                over_30=int((ms > 30).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path, help="New NPZ file")
    parser.add_argument("--start", type=int, default=0, help="Zero-based index")
    parser.add_argument("--count", type=int)
    parser.add_argument("--hybrid", action="store_true", help="Fit only unreliable skeletons")
    parser.add_argument("--reference", type=Path, help="Optional full-recording centerlines.npz")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz" or args.output.exists():
        parser.error("Choose a new .npz output path")
    if args.start < 0 or (args.count is not None and args.count <= 0):
        parser.error("Require start >= 0 and count > 0")
    stop = args.start + args.count if args.count is not None else None
    paths = tiffs(args.folder)[args.start:stop]
    if not paths or (args.count is not None and len(paths) != args.count):
        parser.error("Requested range exceeds the recording")
    cv2.setNumThreads(1)
    started = perf_counter()
    OnlineTracker.warmup()
    warmup_ms = 1000 * (perf_counter() - started)
    data = replay(paths, OnlineTracker(fit_all=not args.hybrid))
    stats = dict(frames=len(paths), warmup_ms=warmup_ms,
                 missing=int((data["source"] == "missing").sum()),
                 review=int(data["review"].sum()),
                 compute_ms=timings(data["compute_ms"]),
                 with_tiff_ms=timings(data["read_ms"] + data["compute_ms"]))
    # Reference data is loaded only after the last online output is final.
    if args.reference:
        section = slice(args.start, stop)
        with np.load(args.reference) as ref:
            if not np.array_equal(data["filenames"], ref["filenames"][section]):
                raise ValueError("Reference TIFF filenames do not match the requested range")
            data.update(compare(data["points"], ref["points"][section]))
        valid = np.isfinite(data["shape_px"])
        stats.update(compared=int(valid.sum()), reversed=int(data["reversed"].sum()))
        if valid.any():
            stats["mean_shape_px"] = float(data["shape_px"][valid].mean())
            stats["mean_direct_px"] = float(data["direct_px"][valid].mean())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        np.savez_compressed(output, **data, start=args.start, warmup_ms=warmup_ms)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
