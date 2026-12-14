"""Analyze a source, choose frames, write them out."""
import csv
import math
import os
import shutil
import subprocess

import numpy as np

from . import video
from .gpu import BatchScorer
from .metrics import dhash
from .select import dedupe, select_global, select_window

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")


class Progress:
    def __init__(self, total, callback=None):
        self.total = total
        self.done = 0
        self.callback = callback

    def tick(self, n=1):
        self.done += n
        if self.callback:
            self.callback(self.done, self.total)


def _score_stream(frames, scorer, batch=8, progress=None):
    scores, exposures, hashes = [], [], []
    buf = []
    for frame in frames:
        buf.append(frame)
        if len(buf) >= batch:
            s, e = scorer(buf)
            scores += s
            exposures += e
            hashes += [dhash(f) for f in buf]
            buf = []
            if progress:
                progress.tick(len(s))
    if buf:
        s, e = scorer(buf)
        scores += s
        exposures += e
        hashes += [dhash(f) for f in buf]
        if progress:
            progress.tick(len(s))
    return np.array(scores), np.array(exposures), hashes


def analyze_video(path, analyze_width=480, limit=None, use_gpu=True, progress_cb=None):
    info = video.probe(path)
    total = info["frames"] if not limit else min(info["frames"], limit)
    scorer = BatchScorer(use_gpu=use_gpu)
    frames = video.iter_frames(path, width=analyze_width, info=info)
    if limit:
        from itertools import islice
        frames = islice(frames, limit)
    prog = Progress(total, progress_cb)
    scores, exposures, hashes = _score_stream(frames, scorer, progress=prog)
    return {"kind": "video", "scores": scores, "exposure": exposures, "hashes": hashes,
            "info": info, "engine": scorer.name, "names": None, "count": len(scores)}


def analyze_images(path, analyze_width=480, use_gpu=True, progress_cb=None):
    import cv2
    files = sorted(f for f in os.listdir(path) if f.lower().endswith(IMAGE_EXT))
    if not files:
        raise ValueError(f"no images in {path}")
    scorer = BatchScorer(use_gpu=use_gpu)
    prog = Progress(len(files), progress_cb)

    def gen():
        for f in files:
            img = cv2.imread(os.path.join(path, f), cv2.IMREAD_COLOR)
            if img is None:
                img = np.zeros((2, 2, 3), np.uint8)
            if analyze_width and img.shape[1] > analyze_width:
                h = int(round(img.shape[0] * analyze_width / img.shape[1]))
                img = cv2.resize(img, (analyze_width, h), interpolation=cv2.INTER_AREA)
            yield img

    scores, exposures, hashes = _score_stream(gen(), scorer, progress=prog)
    return {"kind": "images", "scores": scores, "exposure": exposures, "hashes": hashes,
            "info": {"frames": len(files), "fps": 0.0}, "engine": scorer.name,
            "names": files, "count": len(scores)}


def analyze(source, analyze_width=480, limit=None, use_gpu=True, progress_cb=None):
    if os.path.isdir(source):
        return analyze_images(source, analyze_width, use_gpu, progress_cb)
    return analyze_video(source, analyze_width, limit, use_gpu, progress_cb)


def default_count(result):
    """Postshot's default: two images per second of video."""
    if result["kind"] == "images":
        return result["count"]
    info = result["info"]
    return max(1, int(math.ceil((info["duration"] or info["frames"] / info["fps"]) / 0.5)))


def _hamming(a, b):
    return bin(a ^ b).count("1")


def _refill(idx, scores, allowed, hashes, count, distance):
    """Top the selection back up when dedupe removed too many frames."""
    chosen = set(idx)
    order = [int(i) for i in np.argsort(scores)[::-1] if allowed[i] and i not in chosen]
    for i in order:
        if len(idx) >= count:
            break
        if all(_hamming(hashes[i], hashes[j]) > distance for j in idx):
            idx.append(i)
    for i in order:                       # last resort: accept near-duplicates
        if len(idx) >= count:
            break
        if i not in idx:
            idx.append(i)
    return sorted(idx)


def choose(result, count=None, mode="window", window_sec=0.5,
           max_exposure=None, min_sharpness_pct=None, dedupe_distance=4, min_gap=0):
    """Return (indices, stats). `result` comes from analyze()."""
    scores = result["scores"]
    n = len(scores)
    if n == 0:
        return [], {}
    count = int(count or (default_count(result) if mode == "window" else n))

    allowed = np.ones(n, bool)
    if max_exposure is not None:
        allowed &= result["exposure"] <= max_exposure
    if min_sharpness_pct is not None and 0 < min_sharpness_pct < 100:
        cut = np.percentile(scores, min_sharpness_pct)
        allowed &= scores >= cut

    if mode == "window":
        if result["kind"] == "video":
            fps = result["info"]["fps"] or 30.0
            window = max(1.0, window_sec * fps)
            idx = select_window(scores, count=count, allowed=allowed)
        else:
            idx = select_window(scores, count=count, allowed=allowed)
    else:
        idx = select_global(scores, count, min_gap=min_gap, allowed=allowed)

    if dedupe_distance is not None:
        idx = dedupe(idx, result["hashes"], max_distance=dedupe_distance)
        if len(idx) < count:
            idx = _refill(idx, scores, allowed, result["hashes"], count, dedupe_distance)

    stats = {
        "requested": count,
        "picked": len(idx),
        "rejected_exposure": int((result["exposure"] > max_exposure).sum()) if max_exposure is not None else 0,
        "median_score": float(np.median(scores[idx])) if idx else 0.0,
        "median_score_all": float(np.median(scores)),
    }
    return idx, stats


def write_selection(result, indices, out_dir, source, ext="png", quality=2):
    os.makedirs(out_dir, exist_ok=True)
    names = result.get("names")
    written = []
    if result["kind"] == "images":
        for i in indices:
            src = os.path.join(source, names[i])
            dst = os.path.join(out_dir, f"frame_{i:06d}{os.path.splitext(src)[1].lower()}")
            shutil.copy2(src, dst)
            written.append(dst)
    else:
        written = video.extract_frames(source, indices, out_dir, ext=ext, quality=quality)

    with open(os.path.join(out_dir, "selection.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "file", "sharpness", "exposure", "time_s"])
        fps = result["info"].get("fps") or 0.0
        for p in written:
            stem = os.path.basename(p).split(".")[0]
            try:
                i = int(stem.split("_")[-1])
            except ValueError:
                continue
            t = (i / fps) if fps else 0.0
            w.writerow([i, os.path.basename(p), f"{result['scores'][i]:.6f}",
                        f"{result['exposure'][i]:.6f}", f"{t:.3f}"])
    return written


def colmap_available():
    return bool(shutil.which("colmap"))


def run_colmap(images_dir, workdir):
    """Run COLMAP feature extraction + exhaustive matching. Returns dataset dir."""
    if not colmap_available():
        raise RuntimeError("colmap not on PATH")
    db = os.path.join(workdir, "database.db")
    sparse = os.path.join(workdir, "sparse")
    os.makedirs(sparse, exist_ok=True)
    subprocess.run(["colmap", "feature_extractor", "--database_path", db,
                    "--image_path", images_dir, "--ImageReader.single_camera", "1"], check=True)
    subprocess.run(["colmap", "exhaustive_matcher", "--database_path", db], check=True)
    subprocess.run(["colmap", "mapper", "--database_path", db, "--image_path", images_dir,
                    "--output_path", sparse], check=True)
    return workdir
