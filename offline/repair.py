"""Fit the abnormal intervals from the IRAnalyze pass, one recording at a time."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .results import mask_coverage, publish, write_index
from .tracing import Reference, align, length, runs, trace_span


def load_session(cache):
    info = json.loads((cache / "session.json").read_text(encoding="utf-8"))
    shape = tuple(info["shape"])
    count = info["frames"]
    masks = np.empty((count, (np.prod(shape) + 7) // 8), np.uint8)
    fields = {k: [] for k in ("names", "ir", "reason", "status", "edge", "pixels", "score")}
    start = 0
    for block in sorted(cache.glob("[0-9]???????.npz")):
        with np.load(block) as z:
            if int(block.stem) != start or tuple(z["shape"]) != shape:
                raise ValueError(f"Unexpected block at {block}")
            for key in fields:
                fields[key].append(z[key])
            stop = start + len(fields["names"][-1])
            masks[start:stop] = z["masks"]
            start = stop
    if start != count:
        raise ValueError(f"Incomplete IR pass in {cache}")
    data = {k: np.concatenate(v) for k, v in fields.items()}
    rescaled = np.zeros(count, bool)
    seeds = np.full_like(data["ir"], np.nan)
    with np.load(cache / "area.npz") as z:
        if z["index"].size:
            masks[z["index"]] = z["masks"]
            rescaled[z["index"]] = True
        if z["reacquired"].size:
            seeds[z["reacquired"]] = z["seeds"]
            rescaled[z["reacquired"]] = False
    data.update(shape=shape, masks=masks, rescaled=rescaled, seeds=seeds)
    return data


def prefer_alternate(primary, alternate, masks, shape, typical):
    """Change the winding only if it improves length without sacrificing image fit or continuity."""
    def metrics(points):
        coverage, _ = mask_coverage(points, masks, shape)
        step = np.linalg.norm(np.diff(align(points), axis=0), axis=2).mean(axis=1)
        outliers = np.count_nonzero(np.abs(length(points) / typical - 1) > .2)
        return outliers, coverage.mean(), step.max()

    old_count, old_coverage, old_step = metrics(primary)
    count, coverage, step = metrics(alternate)
    return count < old_count and coverage >= old_coverage and step <= old_step


def fit_interval(data, ref, start, end, device, anchors):
    points = np.full_like(data["ir"][start:end], np.nan)
    if not anchors:
        return points, False
    if device == "cuda":
        # Large differently shaped crops can fragment the CUDA allocator.
        torch.cuda.empty_cache()
    masks = data["masks"][start:end]
    for lo, hi in runs(masks.any(axis=1)):
        points[lo:hi] = trace_span(data, ref, start + lo, start + hi, device)

    # WT's third pass tries the other winding of the same IR endpoints.
    # Reserve it for long folds in which the model substantially shortened.
    retry = (len(anchors) == 2 and end - start > 48 and np.isfinite(points).all()
             and not np.isfinite(data["seeds"][start:end]).any()
             and np.mean(length(points) < .8 * ref.length) > .1)
    if retry:
        other = trace_span(data, ref, start, end, device, alternate=True)
        if prefer_alternate(points, other, masks, data["shape"], ref.length):
            return other, True
    return points, False


def repair(folder, device):
    data = load_session(folder / "ir")
    ref = Reference.from_ir(data)
    bad = data["reason"] != ""
    spans = runs(bad)
    dest = folder / "wt"
    dest.mkdir(exist_ok=True)
    label = folder.parts[-3]
    started = monotonic()
    print(f"{label} {bad.sum()} target frames in {len(spans)} intervals", flush=True)
    for index, (start, end) in enumerate(spans):
        left, right = ref.neighbors(start, end)
        anchors = [k for k in (left, right) if k is not None]
        target = dest / f"{start:08d}-{end:08d}.npz"
        # Resume only matching intervals. Context and session calibration are
        # part of the optimization input, including for a one-sided gap.
        digest = hashlib.sha256(data["masks"][start:end])
        digest.update(data["ir"][anchors])
        digest.update(data["masks"][anchors])
        if np.isfinite(data["seeds"][start:end]).any():
            digest.update(b"dense-IR-seeds")
            digest.update(data["seeds"][start:end])
        digest.update(np.asarray([ref.length, ref.radius]).tobytes())
        key = digest.hexdigest()
        if target.exists():
            with np.load(target) as z:
                if str(z["input_hash"]) == key and np.array_equal(z["anchors"], anchors):
                    continue
        points, alternate_used = fit_interval(data, ref, start, end, device, anchors)
        tmp = target.with_suffix(".part.npz")
        np.savez(tmp, points=points, input_hash=key, anchors=anchors, alternate_used=alternate_used)
        tmp.replace(target)
        if (index + 1) % 10 == 0 or index + 1 == len(spans):
            print(f"{label} {index+1}/{len(spans)} through frame {end-1}, "
                  f"{monotonic()-started:.0f}s", flush=True)
    return data, ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worms", nargs="+")
    args = parser.parse_args()
    folders = [p for p in sorted(args.output.glob("w*/session_*/image_*"))
               if p.is_dir() and (not args.worms or p.parts[-3] in args.worms)]
    if not folders:
        parser.error("No IR sessions found")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for folder in folders:
        publish(folder, *repair(folder, device))
    write_index(args.output)


if __name__ == "__main__":
    main()
