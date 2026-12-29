"""Analyze exported manual centerlines and merge them into reviewed DataHub sessions.

Run from IRAnalyze with pixi run --as-is python ../WormTracer/offline/volume_analysis.py
    <manual root> <camera root> <output root> [--worms w1 w3 ...] [--workers 2]
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from time import monotonic
from uuid import uuid4

import h5py
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WORKSPACE / "IRAnalyze"), str(WORKSPACE / "CBMI_datahub" / "src")]

from ir_analysis import algorithm as ir
from ir_analysis.motion_state import motion_state_to_string
from cbmi_datahub.camera_align.camera_metadata import load_camera_metadata
from cbmi_datahub.camera_align.matcher import match_frames
from cbmi_datahub.camera_align.volume_timestamps import compute_volume_windows
from cbmi_datahub.models.aligned_data import AlignedVolume
from cbmi_datahub.models.raw_data import BehaviorRawData
from cbmi_datahub.pipeline.alignment_engine import AlignmentEngine
from cbmi_datahub.storage.hdf5_common import write_raw_bulk
from cbmi_datahub.storage.raw_store import RawDataStore


def volume_groups(camera, mapping, session, axis):
    """Use the exported file membership, since CSV window times are rounded."""
    if mapping.is_file():
        with mapping.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        numbers = [int(row["volume_number"]) for row in rows]
        names = [[s for s in row["matched_filenames"].split(";") if s] for row in rows]
        if any(len(group) != int(row["matched_frame_count"]) for group, row in zip(names, rows)):
            raise ValueError(f"Inconsistent frame counts in {mapping}")
    else:
        matches = match_frames(camera, compute_volume_windows(str(session)))
        numbers = [match.volume_number for match in matches]
        names = [[frame.filename for frame in match.frames] for match in matches]
    if not np.array_equal(numbers, axis):
        raise ValueError(f"Volume numbers differ from {session}")
    index = {name: i for i, name in enumerate(camera.filenames)}
    if len(index) != camera.n_rows:
        raise ValueError(f"Duplicate camera filenames in {camera.csv_path}")
    groups = [np.array([index[name] for name in group], dtype=int) for group in names]
    frame_volume = np.full(camera.n_rows, -1, np.int64)
    for number, group in zip(numbers, groups):
        if (np.diff(group) <= 0).any() or (frame_volume[group] != -1).any():
            raise ValueError(f"Repeated or out-of-order frames at volume {number}")
        frame_volume[group] = number
    return groups, frame_volume


def analyze_frames(data, camera, params, worm):
    lines = data["points"]
    valid = data["valid"]
    n = camera.n_rows
    if lines.shape != (n, 100, 2) or data["filenames"].tolist() != camera.filenames:
        raise ValueError(f"{worm} centerlines differ from camera frame order")
    if not np.isfinite(lines[valid]).all() or not np.isnan(lines[~valid]).all():
        raise ValueError(f"{worm} centerline validity conflicts with coordinates")
    basis = ir.EigenbasisManager().eigen_basis
    if basis is None:
        raise RuntimeError("IRAnalyze eigenbasis unavailable")
    extra = {name: np.full(n, np.nan) for name in (
        "centerline_length", "head_tail_angle", "head_tail_distance",
        "dphase_smoothed", "ema_velocity",
    )}
    for name in ("head_direction", "tail_direction", "head_centroid", "tail_centroid"):
        extra[name] = np.full((n, 2), np.nan)
    extra["turn_trigger_reason"] = np.full(n, "", dtype=object)
    records = []
    state = None
    for i, points in enumerate(lines):
        if i and i % 10000 == 0:
            print(f"{worm} IRAnalyze {i}/{n}", flush=True)
        record = BehaviorRawData(
            timestamp=float(camera.system_timestamps[i]),
            frame_num=int(camera.image_numbers[i]) if camera.image_numbers is not None else i,
            frame_quality={"behavior_valid": bool(valid[i]), "is_abnormal": not valid[i]},
            head=points[0].tolist(), tail=points[-1].tolist(),
        )
        records.append(record)
        if not valid[i]:
            state = None
            record.curvature = [np.nan] * 100
            record.eigenworm = [np.nan] * 4
            record.body_orientation = [np.nan] * 2
            record.motion_state = record.motion_state_raw = "UNLABELLED"
            continue

        new_run = state is None or data["block_id"][i] != data["block_id"][i - 1] + 1
        if new_run:
            state = ir.AnalysisState(curvature_buffer=deque(maxlen=params.curvature_smooth_window))
        line = [tuple(p) for p in points.tolist()]
        head, tail = line[0], line[-1]
        pair = ir.EndpointPair(head, tail, line)
        segments, _ = ir.extract_endpoint_segments([pair], params.segment_length)
        angle, hd, td, hc, tc, distance = ir.compute_head_tail_angle_and_vectors(head, tail, segments)
        orientation = ir.compute_body_orientation(line, head, tail)
        # The fitted curve always has 100 samples. TURN thresholds use pixel lengths.
        length = np.linalg.norm(np.diff(points.astype(float), axis=0), axis=1).sum()
        motion = ir.analyze_motion(
            line, state.centerline_len_avg, basis, state, params,
            head_tail_angle=angle, head_tail_distance=distance, centerline_is_fitted=True,
        )
        ir._ema_update(state, "centerline_len_avg", float(length), 0.01)
        if orientation is None or motion["eigenworm"] is None or not np.isfinite(motion["curvature"]).all():
            raise ValueError(f"{worm} failed geometry or projection for {camera.filenames[i]}")
        record.body_orientation = orientation.tolist()
        record.curvature = motion["curvature"].tolist()
        record.eigenworm = motion["eigenworm"].tolist()
        record.phase = motion["phase"]
        # IRAnalyze initializes dphase to 0 before a predecessor exists.
        record.dphase = np.nan if new_run else motion["dphase"]
        record.motion_state = motion_state_to_string(motion["motion_state"])
        record.motion_state_raw = motion_state_to_string(motion["motion_state_raw"])
        extra["centerline_length"][i] = length
        extra["head_direction"][i], extra["tail_direction"][i] = hd, td
        extra["head_centroid"][i], extra["tail_centroid"][i] = hc, tc
        for field in ("head_tail_angle", "head_tail_distance", "dphase_smoothed",
                      "ema_velocity", "turn_trigger_reason"):
            extra[field][i] = motion[field]
    return records, extra


def merge_behavior(records, data, axis, groups):
    """Run DataHub on exactly the IR frames assigned to each volume."""
    store = RawDataStore()
    engine = AlignmentEngine(store)
    count = len(axis)
    merged = {
        "behavior_centerline": np.full((count, 100, 2), np.nan),
        "behavior_frame_count": np.array([len(group) for group in groups], dtype=np.int32),
        "behavior_valid_frame_count": np.zeros(count, np.int32),
    }
    vectors = {"head": 2, "tail": 2, "body_orientation": 2, "curvature": 100, "eigenworm": 4}
    for name, width in vectors.items():
        merged["behavior_" + name] = np.full((count, width), np.nan)
    for name in ("behavior_phase", "behavior_dphase"):
        merged[name] = np.full(count, np.nan)
    for name in ("behavior_motion_state", "behavior_motion_state_raw"):
        merged[name] = np.empty(count, dtype=object)
    fields = ["behavior_" + field for field in (
        *vectors, "phase", "dphase", "motion_state", "motion_state_raw",
    )]
    for row, group in enumerate(groups):
        vol = AlignedVolume(volume_number=int(axis[row]))
        if len(group):
            matched = [records[i] for i in group]
            store.behavior_data[:] = matched
            engine._align_behavior(matched[0].timestamp, matched[-1].timestamp, vol)
        for field in fields:
            merged[field][row] = getattr(vol, field)
        good = group[data["valid"][group]]
        merged["behavior_valid_frame_count"][row] = len(good)
        if len(good):
            merged["behavior_centerline"][row] = data["points"][good].mean(axis=0, dtype=float)
    for point, name in ((0, "behavior_head"), (-1, "behavior_tail")):
        np.testing.assert_allclose(merged["behavior_centerline"][:, point], merged[name], atol=1e-10)
    return merged


def write_columns(group, columns):
    for name, values in columns.items():
        if values.dtype.kind in "UO":
            group.create_dataset(name, data=values.astype(object), dtype=h5py.string_dtype())
        else:
            group.create_dataset(name, data=values, chunks=True)


def write_session(stage, source, exported, camera, mapping, params, records, extra, merged):
    shutil.copyfile(source, stage)
    with h5py.File(stage, "r+") as h5:
        history = h5.require_group("processing_history").create_group("centerline_" + uuid4().hex)
        history.attrs.update(dict(h5.attrs))
        h5.attrs.update({
            "processed_from": str(source),
            "processed_by": "WormTracer/offline/volume_analysis.py",
            "processed_at": datetime.now(timezone.utc).isoformat(),
            "processed_params": json.dumps({
                "centerlines": str(exported),
                "camera_metadata": str(camera.csv_path),
                "mapping": str(mapping) if mapping.is_file() else "DataHub match_frames",
                "spatial_smoothing": False,
                "segment_length_px": params.segment_length,
                "curvature_smooth_window": params.curvature_smooth_window,
                "curvature_smooth_sigma": params.curvature_smooth_sigma,
                "phase_smooth_window": params.phase_smooth_window,
                "phase_smooth_sigma": params.phase_smooth_sigma,
                "reset_on_missing_or_block_gap": True,
                "centerline_merge": "pointwise mean over valid matched frames",
                "neuron_reprocessed": False,
                "volume_dphase": "sum of finite increments in both tiers",
            }, ensure_ascii=False),
        })
        h5.move("raw/behavior", history.name + "/raw/behavior")
        raw = h5.create_group("raw/behavior")
        write_raw_bulk(raw, "behavior", records, 0)
        write_columns(raw, extra)
        raw["frame_num"].attrs["source"] = "image_number" if camera.image_numbers is not None else "row index"
        raw["volume_number"].attrs["unmatched"] = -1
        raw["centerline"].attrs["coordinates"] = "head to tail, x y in original IR pixels"
        raw["centerline_length"].attrs["units"] = "pixel"
        raw["head_tail_angle"].attrs["units"] = "degree"
        raw["dphase"].attrs["units"] = "radian per consecutive IR frame"
        counts = json.loads(h5.attrs["raw_counts"])
        counts["behavior"] = len(records)
        h5.attrs["raw_counts"] = json.dumps(counts)
        for tier in ("aligned", "denoised"):
            group = h5[tier]
            for name in merged:
                if name in group:
                    h5.move(group[name].name, f"{history.name}/{tier}/{name}")
            write_columns(group, merged)
            group["behavior_centerline"].attrs["coordinates"] = raw["centerline"].attrs["coordinates"]
            group["behavior_dphase"].attrs["units"] = "radian per volume"
        # Retain the original filter settings with the archived dphase values.
        denoised = h5["denoised"]
        for key in list(denoised.attrs):
            if key.startswith("dphase_"):
                history["denoised"].attrs[key] = denoised.attrs[key]
                del denoised.attrs[key]
        denoised.attrs["dphase_denoise_enabled"] = 0


def process(exported, camera_root, output_root):
    started = monotonic()
    worm = exported.parents[2].name
    worm_dir = camera_root / worm
    camera_dir = worm_dir / exported.parents[1].name
    image_dir = camera_dir / exported.parent.name
    metadata = camera_dir / (image_dir.name.replace("image_", "metadata_", 1) + ".csv")
    mapping = camera_dir / "camera_align_output" / "volume_image_map.csv"
    base, = worm_dir.glob("session_*.h5")
    reviewed = [p for p in (worm_dir / "behavior_labeler_output").glob(base.stem + "_reviewed*.h5")
                if not p.stem.endswith("_labels")]
    source = max(reviewed, key=lambda path: path.stat().st_mtime_ns)
    out = output_root / worm / (source.stem + "_centerline.h5")
    if out.exists():
        raise FileExistsError(out)
    print(f"{worm} {source.name} + {exported.name}", flush=True)
    with h5py.File(source, "r") as h5:
        axis = h5["aligned/volume_numbers"][:]
        np.testing.assert_array_equal(axis, h5["denoised/volume_numbers"][:])
        for tier in ("aligned", "denoised"):
            if h5[tier]["behavior_motion_state_manual"].shape != axis.shape:
                raise ValueError(f"{source} has inconsistent manual labels")
    camera = load_camera_metadata(metadata, image_dir)
    groups, frame_volume = volume_groups(camera, mapping, source, axis)
    with np.load(exported) as archive:
        data = {k: archive[k] for k in (
            "points", "valid", "filenames", "block_id", "manual", "source", "review",
        )}
    params = ir.AnalysisParams()
    records, extra = analyze_frames(data, camera, params, worm)
    extra.update(centerline=data["points"], filename=data["filenames"], volume_number=frame_volume)
    for name in ("valid", "block_id", "manual", "source", "review"):
        extra[name] = data[name]
    print(f"{worm} DataHub {len(axis)} volumes", flush=True)
    merged = merge_behavior(records, data, axis, groups)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.with_suffix(f".{uuid4().hex}.partial")
    try:
        write_session(stage, source, exported, camera, mapping, params, records, extra, merged)
        with h5py.File(stage, "r") as saved:
            np.testing.assert_array_equal(saved["raw/behavior/centerline"][:], data["points"])
            for tier in ("aligned", "denoised"):
                np.testing.assert_array_equal(saved[tier]["volume_numbers"][:], axis)
                np.testing.assert_array_equal(saved[tier]["behavior_centerline"][:],
                                              merged["behavior_centerline"])
        # Publish only a closed, checked file. Creating the link also rejects concurrent writes.
        os.link(stage, out)
    finally:
        stage.unlink(missing_ok=True)
    covered = np.count_nonzero(merged["behavior_valid_frame_count"])
    print(f"{worm} {data['valid'].sum()}/{len(records)} frames, {covered}/{len(axis)} volumes, "
          f"{monotonic() - started:.1f}s -> {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manual_root", type=Path)
    parser.add_argument("camera_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--worms", nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    inputs = [p for p in sorted(args.manual_root.resolve().glob("w*/session_*/image_*/centerlines.npz"))
              if not args.worms or p.parents[2].name in args.worms]
    names = [p.parents[2].name for p in inputs]
    if not inputs or len(set(names)) != len(inputs) or (args.worms and set(names) != set(args.worms)):
        parser.error("Expected one centerlines.npz per selected worm")
    roots = args.camera_root.resolve(), args.output_root.resolve()
    if args.workers == 1:
        for path in inputs:
            process(path, *roots)
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(process, path, *roots) for path in inputs]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
