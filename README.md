# SplatFrame

**Pick the best frames from any video for Gaussian splatting.**

Every 3DGS pipeline starts the same way: dump frames from a video on a timer, then hope. Blurred
frames poison the feature matches (COLMAP/GLOMAP) and produce floaters in the splat. SplatFrame
replaces that blind step: it scores every frame and keeps the good ones, with a coverage guarantee
so you don't end up with 40 frames of the same corner.

## What it does

1. **Decodes** the video (or reads a folder of images) at a small working width for speed.
2. **Scores** every frame — sharpness, exposure, perceptual hash. On CUDA/MPS the scoring is batched on the GPU.
3. **Selects** — by default the sharpest frame in every time window (0.5 s), or globally the best N.
4. **Extracts** only the chosen frames at full resolution, in one ffmpeg pass.
5. **Writes** `frames/` + `selection.csv` (index, score, timestamp) — ready for any trainer.

## Why not just `ffmpeg -vf fps=2`?

| | uniform / every-N frames | SplatFrame |
|---|---|---|
| Motion blur | kept | scored and avoided |
| Coverage | fixed grid | one pick per window, no clustering |
| Duplicates | kept | perceptual-hash dedupe |
| Blown / black frames | kept | exposure penalty + optional cutoff |
| Output count | approximate | exactly what you ask for |
| GPU | no | CUDA / MPS batch scoring |

nerfstudio's `ns-process-data video` uses `ffmpeg thumbnail` (uniform) or `random.sample`. Blender's
sequencer (the usual tutorial route) just exports every frame. Neither looks at image quality.

## Install

```bash
pip install -e .            # core (numpy + opencv + ffmpeg on PATH)
pip install -e ".[gui]"     # + PySide6 desktop app
pip install -e ".[gpu]"     # + torch for CUDA scoring
```

`ffmpeg` and `ffprobe` must be on `PATH`.

## Desktop app

```bash
splatframe-gui
```

Drop a video (or an image folder) on the window, choose the frame count, press **Select Best Frames**.
Thumbnails of the kept frames appear as they are written; **Open output folder** takes you to them.

## CLI

```bash
splatframe clip.mp4 -o frames                  # ~2 frames per second of video
splatframe clip.mp4 -o frames --count 200      # exact number
splatframe clip.mp4 -o frames --mode global --min-gap 5
splatframe photos/ -o best --count 60          # folder of images
splatframe clip.mp4 -o frames --max-exposure 0.15 --min-sharpness-pct 15
splatframe clip.mp4 -o frames --colmap         # also run COLMAP + mapper
```

Useful flags: `--window` (seconds), `--analyze-width` (0 = full res), `--no-gpu`,
`--no-dedupe`, `--format png|jpg`, `--dry-run`, `--json`.

## The sharpness metric

SplatFrame uses the same focus measure Postshot applies in *Image Selection → Use Best Images*,
recovered by decompiling `Image.Sharpness.sharpness` from Postshot 1.1.69:

```
Y = 0.2126·R + 0.7152·G + 0.0722·B          # Rec.709 luma, linear light
L = 4·Y(x,y) − Y(x−1,y) − Y(x+1,y) − Y(x,y−1) − Y(x,y+1)
sharpness = stddev(L)
```

It is the classic variance-of-Laplacian focus measure, evaluated in linear RGB. Motion-blurred
frames score low, crisp frames score high. SplatFrame reports the same value but uses it more
aggressively: it drops duplicates, penalises exposure, and re-fills windows instead of always
keeping a frame.

## Compatibility

SplatFrame outputs a plain folder of images, which every trainer accepts:

| Trainer | Input | How to use |
|---|---|---|
| **Postshot** | video / images / .psht | import the frames folder |
| **Brush** (`ArthurBrussee/brush`) | COLMAP dataset | `--colmap`, or run COLMAP yourself |
| **LichtFeld Studio** | COLMAP dataset | point its dataset loader at the output |
| **gsplat / nerfstudio (`splatfacto`)** | COLMAP dataset | `ns-train splatfacto --data <out>` |
| **OpenSplat** | COLMAP or Nerfstudio | same output folder |
| **GLOMAP** | image folder | `run_glomap.py --image_path <out>` |

Poses are *not* computed here — that stays COLMAP/GLOMAP's job. `--colmap` will run it for you if
it is installed.

## Speed

Two passes: a fast low-resolution scan, then one ffmpeg pass that only encodes the chosen frames.
On a 4K / 30 fps / 95 s clip (~2 800 frames): roughly 40–60 s to score on CPU at 480 px. GPU scoring
is on by default and kicks in when torch with CUDA/MPS is installed; turn it off with `--no-gpu`.
Full-resolution extraction of 190 frames takes a few seconds.

## Layout

```
splatframe/
  metrics.py    sharpness, exposure penalty, dhash
  select.py     window / global / dedupe
  video.py      ffprobe + ffmpeg decode and extraction
  gpu.py        batched CUDA/MPS scoring (optional)
  pipeline.py   analyze → choose → write
  cli.py        command line
  gui.py        PySide6 desktop app
tests/
```

## Roadmap

- [ ] PyInstaller one-file `.exe` for Windows
- [ ] Rolling-shutter / motion-direction detection (anisotropic blur)
- [ ] Overlap estimation between frames (skip near-identical views, not just identical pixels)
- [ ] Optional semantic mask import (remove people / background before scoring)
- [ ] Batch mode: watch a folder and process videos as they land
