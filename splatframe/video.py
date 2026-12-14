"""ffmpeg-backed video probing, decoding and frame extraction."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np


def _exe(name):
    path = shutil.which(name)
    if path:
        return path
    local = os.path.join(os.path.dirname(sys.executable), name + ".exe")
    if os.path.exists(local):
        return local
    raise RuntimeError(f"{name} not found on PATH")


def probe(path):
    """Return dict(frames, fps, width, height, duration)."""
    cmd = [_exe("ffprobe"), "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=nb_frames,r_frame_rate,width,height:format=duration",
           "-of", "json", path]
    info = json.loads(subprocess.check_output(cmd))
    st = info["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    fps = float(num) / float(den or 1)
    duration = float(info.get("format", {}).get("duration") or 0.0)
    frames = int(st["nb_frames"]) if str(st.get("nb_frames", "")).isdigit() else int(round(duration * fps))
    return {"frames": frames, "fps": fps, "width": int(st["width"]),
            "height": int(st["height"]), "duration": duration}


def iter_frames(path, width=None, info=None):
    """Yield BGR frames in order, optionally scaled to `width`."""
    info = info or probe(path)
    if width and width != info["width"]:
        w = int(width)
        h = int(round(info["height"] * w / info["width"] / 2)) * 2
        vf = ["-vf", f"scale={w}:{h}:flags=area"]
    else:
        w, h = info["width"], info["height"]
        vf = []
    cmd = [_exe("ffmpeg"), "-v", "error", "-noautorotate", "-i", path, "-map", "0:v:0", *vf,
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1 << 24)
    frame_bytes = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def extract_frame(path, index, fps, out_path, quality=2):
    """Write one frame at full resolution as JPEG/PNG (by extension)."""
    ts = index / fps if fps else 0.0
    cmd = [_exe("ffmpeg"), "-v", "error", "-y", "-ss", f"{ts:.6f}", "-i", path,
           "-frames:v", "1", "-q:v", str(quality), out_path]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def extract_frames(path, indices, out_dir, ext="png", quality=2):
    """Extract many frames in a single decode pass, named frame_<index>.<ext>."""
    os.makedirs(out_dir, exist_ok=True)
    indices = sorted(set(int(i) for i in indices))
    if not indices:
        return []
    for f in os.listdir(out_dir):
        if f.startswith("frame_") and f.endswith("." + ext):
            os.remove(os.path.join(out_dir, f))
    expr = "+".join(f"eq(n\\,{i})" for i in indices)
    pattern = os.path.join(out_dir, f"frame_%06d.{ext}")
    cmd = [_exe("ffmpeg"), "-v", "error", "-y", "-i", path,
           "-vf", f"select={expr}", "-vsync", "0", "-frame_pts", "1"]
    if ext.lower() in ("jpg", "jpeg"):
        cmd += ["-q:v", str(quality)]
    cmd.append(pattern)
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        # too many select terms: fall back to one seek per frame
        info = probe(path)
        for i in indices:
            extract_frame(path, i, info["fps"],
                          os.path.join(out_dir, f"frame_{i:06d}.{ext}"), quality)
    written = []
    for f in sorted(os.listdir(out_dir)):
        if f.startswith("frame_") and f.endswith("." + ext):
            written.append(os.path.join(out_dir, f))
    return written
