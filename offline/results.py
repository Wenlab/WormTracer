"""Merge, orient and export the two passes in original TIFF coordinates."""

import csv
import json
from pathlib import Path

import numpy as np

from .orientation import endpoint_distances, orient
from .tracing import length, runs


def mask_coverage(points, packed, shape):
    """Sample packed IR masks without expanding the full recording into RAM."""
    height, width = shape
    x, y = np.nan_to_num(points, nan=-1).transpose(2, 0, 1)
    outside = (x < 0) | (x > width - 1) | (y < 0) | (y > height - 1)
    offsets = np.rint(y).astype(np.int32) * width + np.rint(x).astype(np.int32)
    offsets[outside] = 0
    byte = np.take_along_axis(packed, offsets // 8, axis=1)
    inside = ((byte >> (7 - offsets % 8)) & 1).astype(bool)
    return (inside & ~outside).mean(axis=1), outside.any(axis=1)


def camera_id(name):
    suffix = Path(name).stem.rsplit("_", 1)[-1]
    return int(suffix) if suffix.isdecimal() else -1


def publish(folder, data, ref):
    info = json.loads((folder / "ir" / "session.json").read_text(encoding="utf-8"))
    points = data["ir"].copy()
    failed = data["reason"] != ""
    context = np.full((len(points), 2), -1, dtype=int)
    for start, end in runs(failed):
        path = folder / "wt" / f"{start:08d}-{end:08d}.npz"
        with np.load(path) as z:
            points[start:end] = z["points"]
            for anchor in z["anchors"]:
                context[start:end, int(anchor >= end)] = anchor

    shape = data["shape"]
    points, stretched, corrected, switches, votes = orient(points, shape, ref.length, failed)
    valid = np.isfinite(points).all(axis=(1, 2))
    source = np.where(valid, np.where(failed, "WT", "IR"), "missing")
    mask_kind = np.where(data["rescaled"], "scaled_IR", "IR")
    mask_kind[np.isfinite(data["seeds"]).all(axis=(1, 2))] = "new_IR"
    distances = endpoint_distances(points, shape)
    lengths = length(points)
    covered, outside = mask_coverage(points, data["masks"], shape)
    step = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=2).mean(axis=1)]
    nearer = distances[:, 0] < distances[:, 1]
    block_id = np.array([camera_id(s) for s in data["names"]])
    checks = dict(missing=~valid, edge=data["edge"], outside=valid & outside,
                  low_coverage=valid & (covered < .90),
                  length_outlier=(lengths < .8 * ref.length) | (lengths > 1.2 * ref.length),
                  jump=step > 30, direction_switch=switches,
                  extended_conflict=stretched & ~nearer)
    review = np.logical_or.reduce(list(checks.values()))

    summary = dict(source=info["source"], image_shape=list(shape), frames=len(points),
                   ir_kept=int((source == "IR").sum()), ir_failed=int(failed.sum()),
                   wt_intervals=len(runs(failed)), wt_fitted=int((source == "WT").sum()),
                   missing=int((~valid).sum()), scaled_masks=int(data["rescaled"].sum()),
                   reacquired=int((mask_kind == "new_IR").sum()),
                   reference_length_px=ref.length if np.isfinite(ref.length) else None,
                   votes=votes, head_nearer=int(nearer.sum()), extended=int(stretched.sum()),
                   reversed_after_vote=int(corrected.sum()), review=int(review.sum()),
                   checks={name: int(flag.sum()) for name, flag in checks.items()})
    if (failed & valid).any():
        summary["wt_median_inside"] = float(np.median(covered[failed & valid]))

    with (folder / "quality.part.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "filename", "block_id", "source", "ir_status", "ir_reason",
                         "ir_score", "mask", "context_left", "context_right", "length_px",
                         "inside_fraction", "head_distance_px", "tail_distance_px", "extended",
                         "reversed_after_vote", "step_px", "review"])
        for i, name in enumerate(data["names"]):
            flags = "|".join(key for key, flag in checks.items() if flag[i])
            writer.writerow([i, name, block_id[i], source[i], data["status"][i], data["reason"][i],
                             round(data["score"][i], 5), mask_kind[i], *context[i],
                             round(float(lengths[i]), 3), covered[i], *distances[i].round(3),
                             int(stretched[i]), int(corrected[i]), round(float(step[i]), 3), flags])
    np.savez_compressed(folder / "centerlines.part.npz", points=points, ir_points=data["ir"],
                        filenames=data["names"], block_id=block_id, source=source,
                        ir_reason=data["reason"], review=review, extended=stretched,
                        reversed_after_vote=corrected, direction_switch=switches)
    text = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    (folder / "summary.part.json").write_text(text, encoding="utf-8")
    for name in ("centerlines.npz", "quality.csv", "summary.json"):
        target = folder / name
        target.with_suffix(".part" + target.suffix).replace(target)
    print(f"{folder.parts[-3]} {len(points)} TIFFs, {summary['wt_fitted']} WT, "
          f"{summary['missing']} missing, {summary['review']} for review", flush=True)


def write_index(output):
    keys = ["frames", "ir_kept", "wt_fitted", "wt_intervals", "missing", "extended",
            "head_nearer", "review", "edge", "length_outlier", "low_coverage", "outside",
            "jump", "direction_switch", "extended_conflict"]
    tmp = output / "summary.part.csv"
    with tmp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["worm", *keys, "centerlines", "quality"])
        for path in sorted(output.glob("w*/session_*/image_*/summary.json")):
            info = json.loads(path.read_text(encoding="utf-8"))
            info.update(info["checks"])
            folder = path.parent.relative_to(output)
            writer.writerow([folder.parts[0], *(info[key] for key in keys),
                             folder / "centerlines.npz", folder / "quality.csv"])
    tmp.replace(output / "summary.csv")
