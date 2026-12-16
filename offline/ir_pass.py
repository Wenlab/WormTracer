"""Run IRAnalyze in acquisition order, using its own Python environment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np

IR_ROOT = Path(__file__).resolve().parents[2] / "IRAnalyze"
CHUNK = 2048
N_POINTS = 100


def tiffs(folder):
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".tif", ".tiff"})
    if not files:
        raise ValueError(f"No TIFFs in {folder}")
    return files


def sample_line(points):
    """Use the whole visible IR skeleton path, including both endpoints."""
    coords = np.asarray(points, dtype=float).reshape(-1, 2)
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
    if not np.isfinite(distance[-1]) or distance[-1] <= 0:
        return np.full((N_POINTS, 2), np.nan, np.float32)
    grid = np.linspace(0, distance[-1], N_POINTS)
    return np.column_stack([np.interp(grid, distance, xy) for xy in coords.T]).astype(np.float32)


def reasons_for(result, line, params):
    quality = result.frame_quality
    reasons = list(quality["reasons"])
    if quality["is_abnormal"] and not reasons:
        reasons.append("geometry")
    if result.anomaly_score >= params.anomaly_threshold:
        reasons.append("tracking")
    if not np.isfinite(line).all():
        reasons.append("missing_line")
    if not quality["behavior_valid"] and not reasons:
        reasons.append("invalid")
    return "|".join(reasons)


def retry_mask(raw, original, lost, minimum_area, threshold, preprocess):
    """Retain the first adequately sized IR component that covers the animal."""
    best = original
    for scale in ((.6, .5) if lost else (.7, .5)):
        scaled = cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        binary = preprocess(scaled, threshold, [])["binary"]
        large = cv2.resize(binary, raw.shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT)
        _, labels = cv2.connectedComponents(large)
        # For object loss the previous contour can be unrelated to the animal.
        support = labels.ravel() if lost else labels[original > 0]
        overlap = np.bincount(support, minlength=1)
        overlap[0] = 0
        if overlap.max() > .8 * original.sum():
            candidate = labels == overlap.argmax()
            if candidate.sum() > 1.08 * best.sum():
                best = candidate
        if best.sum() >= minimum_area:
            break
    return best


def recover_area(cache):
    """Retry IRAnalyze at lower magnification where its top-hat lost broad folds."""
    info = json.loads((cache / "session.json").read_text(encoding="utf-8"))
    sys.path.insert(0, info["ir_source"])
    from ir_analysis import algorithm as ir
    from ir_analysis.frame_quality import select_body

    cv2.setNumThreads(1)
    height, width = info["shape"]
    source = Path(info["source"])
    replacements, indices = [], []
    reacquired, seeds = [], []
    params = ir.AnalysisParams(threshold=info["params"]["threshold"])
    state = ir.AnalysisState()
    blocks = sorted(cache.glob("[0-9]???????.npz"))
    accepted = []
    for block in blocks:
        with np.load(block) as data:
            accepted.extend(data["pixels"][(data["status"] == "normal") & (data["reason"] == "")])
    minimum_area = .7 * np.median(accepted) if accepted else params.frame_quality.min_body_pixels
    for block in blocks:
        with np.load(block) as data:
            lost = np.char.find(data["reason"], "object_lost") >= 0
            retry = np.flatnonzero(lost | (np.char.find(data["reason"], "area") >= 0))
            if not len(retry):
                continue
            names, masks = data["names"], data["masks"]
        for k in retry:
            index = int(block.stem) + k
            raw = cv2.imread(str(source / names[k]), cv2.IMREAD_GRAYSCALE)
            if lost[k]:
                # Discard the prior contour if the tracker latched onto a speck.
                pre = ir.preprocess_frame(raw, params.threshold)
                result = ir.process_frame(pre["binary"], pre["edge_enhanced"], None,
                                          None, params, state)
                line = sample_line(result.centerline)
                if result.frame_quality["status"] == "normal" and not reasons_for(result, line, params):
                    body, _ = select_body(pre["binary"], np.asarray(result.contour))
                    replacements.append(np.packbits(body))
                    indices.append(index)
                    reacquired.append(index)
                    seeds.append(line)
                    continue
            original = np.unpackbits(masks[k], count=height * width).reshape(height, width)
            candidate = retry_mask(raw, original, lost[k], minimum_area,
                                   params.threshold, ir.preprocess_frame)
            if candidate is not original:
                replacements.append(np.packbits(candidate))
                indices.append(index)
    tmp = cache / "area.part.npz"
    np.savez_compressed(tmp, index=np.asarray(indices, dtype=int), masks=replacements,
                        reacquired=np.asarray(reacquired, dtype=int), seeds=seeds)
    tmp.replace(cache / "area.npz")
    print(f"{source.parts[-3]} recovered {len(indices)} masks, {len(seeds)} IR seeds", flush=True)


def extract(folder, dest, ir_root, threshold):
    dest.mkdir(parents=True, exist_ok=True)
    cache = dest / "ir"
    if cache.exists():
        raise FileExistsError(f"{cache} already exists. Use a fresh output directory for a new IR pass.")
    with TemporaryDirectory(dir=dest) as staging:
        pending = Path(staging) / "ir"
        pending.mkdir()
        extract_frames(folder, pending, ir_root, threshold)
        recover_area(pending)
        pending.rename(cache)


def extract_frames(folder, cache, ir_root, threshold):
    sys.path.insert(0, str(ir_root))
    from ir_analysis import algorithm as ir
    from ir_analysis.frame_quality import select_body

    cv2.setNumThreads(1)
    params = ir.AnalysisParams(threshold=threshold)
    state = ir.AnalysisState()
    last_contour = None
    files = tiffs(folder)
    started = monotonic()
    shape = None
    abnormal = 0
    for start in range(0, len(files), CHUNK):
        paths = files[start:start + CHUNK]
        rows, masks = [], []
        for path in paths:
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.ndim != 2 or raw.dtype != np.uint8:
                raise ValueError(f"Expected an 8-bit grayscale TIFF at {path}")
            if shape is None:
                shape = raw.shape
            if shape != raw.shape:
                raise ValueError(f"Image dimensions changed at {path}")

            pre = ir.preprocess_frame(raw, params.threshold, list(params.edge_enhance_methods))
            result = ir.process_frame(pre["binary"], pre["edge_enhanced"], last_contour,
                                      None, params, state)
            # We only export geometry. Bound IR's unused motion smoothing history.
            del state.curvature_buffer[:-params.curvature_smooth_window]
            if result.contour_raw is not None and result.contour:
                last_contour = np.asarray(result.contour, np.int32).reshape(-1, 1, 2)
            line = sample_line(result.centerline)
            reasons = reasons_for(result, line, params)
            abnormal += bool(reasons)
            quality = result.frame_quality
            # Preserve holes in the original foreground selected by IRAnalyze.
            body, _ = select_body(pre["binary"], np.asarray(result.contour))
            if not body.any():
                body = pre["binary"] > 0
            masks.append(np.packbits(body))
            rows.append((path.name, line, reasons, quality["status"], result.anomaly_score,
                         result.near_edge, quality["measurements"]["body_pixels"]))

        name, line, reason, status, score, edge, pixels = zip(*rows)
        target = cache / f"{start:08d}.npz"
        tmp = target.with_suffix(".part.npz")
        np.savez_compressed(tmp, names=name, ir=line, reason=reason, status=status, score=score,
                            edge=edge, pixels=pixels, masks=masks, shape=shape)
        tmp.replace(target)
        elapsed = monotonic() - started
        print(f"{folder.parts[-3]} {start + len(paths)}/{len(files)}  WT={abnormal}  "
              f"{elapsed:.0f}s", flush=True)

    info = dict(source=str(folder), ir_source=str(ir_root), shape=shape, frames=len(files),
                abnormal=abnormal, points=N_POINTS, params=asdict(params))
    tmp = cache / "session.tmp"
    tmp.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache / "session.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Folder containing w*/session_*/image_*")
    parser.add_argument("output", type=Path)
    parser.add_argument("--ir-root", type=Path, default=IR_ROOT)
    parser.add_argument("--threshold", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worms", nargs="+", help="For example w1 w3")
    args = parser.parse_args()
    root = args.root.resolve()
    folders = [p for p in sorted(root.glob("w*/session_*/image_*"))
               if p.is_dir() and (not args.worms or p.parent.parent.name in args.worms)]
    if not folders:
        parser.error(f"No matching image folders under {root}")
    out = args.output.resolve()
    if args.workers == 1:
        for folder in folders:
            extract(folder, out / folder.relative_to(root), args.ir_root.resolve(), args.threshold)
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(extract, folder, out / folder.relative_to(root),
                               args.ir_root.resolve(), args.threshold) for folder in folders]
        for task in futures:
            task.result()


if __name__ == "__main__":
    main()
