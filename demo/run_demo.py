"""Run the upstream 19.5 demo on bundled data and check its outputs."""
from pathlib import Path
import json
import os
import platform
import random
import shutil
import subprocess
import time
import zipfile

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import yaml
from WormTracer import wt

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"

def main():
    data = DEMO / "data"
    results = DEMO / "results"
    data.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    archive = ROOT / "Sample Images" / "WT_binary_multipage_tiff.zip"
    with zipfile.ZipFile(archive) as z:
        # Extract only TIFF basenames from the trusted repository sample archive.
        for item in z.infolist():
            if item.filename.lower().endswith((".tif", ".tiff")) and not Path(item.filename).name.startswith("._"):
                target = data / Path(item.filename).name
                if not target.exists():
                    target.write_bytes(z.read(item))
    dataset = data / "WT_binary.tif"
    with Image.open(dataset) as im:
        frames, size = im.n_frames, im.size
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(8)
    plt.show = lambda *args, **kwargs: plt.close("all")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is missing from the pixi environment")
    plt.rcParams["animation.ffmpeg_path"] = ffmpeg
    print(f"Input: {frames} frames, {size}; torch={torch.__version__}; CUDA={torch.cuda.is_available()}", flush=True)
    before = set(results.iterdir())
    started = time.perf_counter()
    wt.run(str(DEMO / "config.yaml"), str(dataset), str(results))
    elapsed = time.perf_counter() - started
    out, = set(results.iterdir()) - before
    xs, = out.glob("*_x.csv")
    ys, = out.glob("*_y.csv")
    x, y = np.loadtxt(xs, delimiter=","), np.loadtxt(ys, delimiter=",")
    params = yaml.safe_load((DEMO / "config.yaml").read_text(encoding="utf-8-sig"))
    assert x.shape == y.shape == (frames, params["plot_n"]), (x.shape, y.shape)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert (x >= 0).all() and (x < size[0]).all()
    assert (y >= 0).all() and (y < size[1]).all()
    png_dir, = out.glob("*_png")
    png_count = len(list(png_dir.glob("*.png")))
    assert png_count == frames, png_count
    movie, = out.glob("*.mp4")
    assert movie.stat().st_size > 0
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_frames,width,height", "-of", "json", str(movie)
    ], text=True))
    assert int(probe["streams"][0]["nb_read_frames"]) == frames
    tif, = out.glob("*.tif")
    with Image.open(tif) as im:
        assert im.n_frames == frames
    indices = np.linspace(0, frames - 1, 6, dtype=int)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    with Image.open(dataset) as im:
        for ax, idx in zip(axes.flat, indices):
            im.seek(int(idx))
            ax.imshow(np.array(im), cmap="gray")
            ax.plot(x[idx], y[idx], "r-", lw=1.4)
            ax.scatter(x[idx, 0], y[idx, 0], c="lime", s=20)
            ax.set_title(f"Frame {idx}")
            ax.axis("off")
    fig.savefig(DEMO / "preview.png", dpi=140)
    plt.close(fig)
    summary = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python": platform.python_version(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "input_frames": frames, "input_size": size, "coordinates_shape": list(x.shape),
        "elapsed_seconds": round(elapsed, 2), "output_directory": str(out),
        "png_frames": png_count, "movie_probe": probe,
        "validation": "passed: shapes, finite coordinates, bounds, PNG/TIFF/MP4 frame counts",
    }
    (DEMO / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
