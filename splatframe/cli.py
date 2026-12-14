"""Command line interface."""
import argparse
import json
import sys
import time

from . import pipeline


def _bar(done, total):
    width = 30
    frac = done / total if total else 1
    filled = int(width * frac)
    sys.stderr.write(f"\r[{'#' * filled}{'.' * (width - filled)}] {done}/{total}")
    sys.stderr.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="splatframe",
        description="Pick the best frames from a video (or a folder of images) for Gaussian splatting.")
    ap.add_argument("source", help="video file or folder of images")
    ap.add_argument("-o", "--out", default="frames", help="output folder (default: frames)")
    ap.add_argument("--count", type=int, default=0, help="how many frames to keep (0 = about 2 per second)")
    ap.add_argument("--mode", choices=["window", "global"], default="window",
                    help="window = sharpest per time slot (Postshot-like); global = best overall")
    ap.add_argument("--window", type=float, default=0.5, help="window length in seconds for --mode window")
    ap.add_argument("--min-gap", type=int, default=0, help="minimum spacing in frames for --mode global")
    ap.add_argument("--analyze-width", type=int, default=480,
                    help="decode width used for scoring (0 = full resolution)")
    ap.add_argument("--no-gpu", action="store_true", help="disable CUDA/MPS scoring")
    ap.add_argument("--max-exposure", type=float, default=None,
                    help="reject frames whose exposure penalty exceeds this (e.g. 0.15)")
    ap.add_argument("--min-sharpness-pct", type=float, default=None,
                    help="reject frames below this sharpness percentile (e.g. 10)")
    ap.add_argument("--no-dedupe", action="store_true", help="keep near-identical frames")
    ap.add_argument("--dedupe-distance", type=int, default=4, help="hamming distance for dedupe")
    ap.add_argument("--format", choices=["png", "jpg"], default="png", help="output image format")
    ap.add_argument("--quality", type=int, default=2, help="jpg quality (2 = best)")
    ap.add_argument("--colmap", action="store_true", help="run COLMAP + mapper on the result")
    ap.add_argument("--dry-run", action="store_true", help="score and select, write nothing")
    ap.add_argument("--json", action="store_true", help="print a json summary")
    args = ap.parse_args(argv)

    t0 = time.time()
    result = pipeline.analyze(args.source, analyze_width=args.analyze_width,
                              use_gpu=not args.no_gpu, progress_cb=_bar)
    sys.stderr.write("\n")

    indices, stats = pipeline.choose(
        result, count=args.count or None, mode=args.mode, window_sec=args.window,
        max_exposure=args.max_exposure, min_sharpness_pct=args.min_sharpness_pct,
        dedupe_distance=None if args.no_dedupe else args.dedupe_distance,
        min_gap=args.min_gap)

    written = []
    if not args.dry_run:
        written = pipeline.write_selection(result, indices, args.out, args.source,
                                           ext=args.format, quality=args.quality)

    summary = {
        "source": args.source,
        "engine": result["engine"],
        "frames_scanned": result["count"],
        "selected": len(indices),
        "stats": stats,
        "out": None if args.dry_run else args.out,
        "seconds": round(time.time() - t0, 1),
    }

    if args.colmap and not args.dry_run:
        try:
            pipeline.run_colmap(args.out, args.out)
            summary["colmap"] = "ok"
        except Exception as e:  # noqa: BLE001
            summary["colmap"] = f"failed: {e}"

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"scanned {summary['frames_scanned']} frames with {summary['engine']} in {summary['seconds']}s")
        print(f"selected {summary['selected']} of {result['count']} (requested {stats.get('requested')})")
        if not args.dry_run:
            print(f"written to {args.out}")
        if "colmap" in summary:
            print(f"colmap: {summary['colmap']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
