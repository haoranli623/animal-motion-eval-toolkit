#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch render GLB files to MP4.")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--blender-bin", type=Path, required=True)
    parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    parser.add_argument("--layout", required=True, choices=["id_pred_mesh", "flat_glb"])
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--res-x", type=int, default=960)
    parser.add_argument("--res-y", type=int, default=540)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-existing-readable", action="store_true")
    parser.add_argument("--keep-frames", action="store_true")
    parser.add_argument("--gpu-id", default=None)
    return parser.parse_args()


def validate_video(path: Path) -> bool:
    import cv2

    if not path.exists() or path.stat().st_size <= 0:
        return False
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    return bool(ok and frame is not None)


def collect_inputs(root: Path, layout: str) -> list[tuple[str, Path]]:
    if layout == "id_pred_mesh":
        rows = [(p.parent.name, p) for p in sorted(root.glob("*/pred_mesh.glb"))]
    else:
        rows = [(p.stem, p) for p in sorted(root.glob("*.glb"))]
    seen = set()
    out = []
    for key, path in rows:
        if key in seen:
            raise RuntimeError(f"Duplicate key: {key}")
        seen.add(key)
        out.append((key, path))
    return out


def main() -> None:
    args = parse_args()
    if not args.input_root.exists():
        raise FileNotFoundError(args.input_root)
    if not args.blender_bin.exists():
        raise FileNotFoundError(args.blender_bin)
    args.output_root.mkdir(parents=True, exist_ok=True)

    items = collect_inputs(args.input_root, args.layout)
    if args.limit is not None:
        items = items[: max(0, args.limit)]
    render_one = Path(__file__).resolve().parent / "render_one_glb.py"
    manifest_rows = []
    rendered = skipped = failed = 0

    for index, (key, glb_path) in enumerate(items, start=1):
        out_mp4 = args.output_root / key / "rf_model" / f"{key}.mp4"
        work_dir = args.output_root / "_frames" / key
        t0 = time.time()
        status = "rendered"
        error = ""
        if args.skip_existing_readable and validate_video(out_mp4):
            status = "skipped_existing_readable"
            skipped += 1
        else:
            cmd = [
                sys.executable,
                str(render_one),
                "--glb-path",
                str(glb_path),
                "--out-mp4",
                str(out_mp4),
                "--blender-bin",
                str(args.blender_bin),
                "--ffmpeg-bin",
                args.ffmpeg_bin,
                "--work-dir",
                str(work_dir),
                "--fps",
                str(args.fps),
                "--res-x",
                str(args.res_x),
                "--res-y",
                str(args.res_y),
                "--max-frames",
                str(args.max_frames),
            ]
            if args.overwrite:
                cmd.append("--overwrite")
            if args.keep_frames:
                cmd.append("--keep-frames")
            env = os.environ.copy()
            if args.gpu_id is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
                env["EGL_VISIBLE_DEVICES"] = str(args.gpu_id)
                env["NVIDIA_VISIBLE_DEVICES"] = str(args.gpu_id)
            print(f"[{index}/{len(items)}] {key}", flush=True)
            proc = subprocess.run(cmd, env=env)
            if proc.returncode == 0 and validate_video(out_mp4):
                rendered += 1
            else:
                status = "failed"
                failed += 1
                error = f"render_one_glb_exit_code={proc.returncode}"
        manifest_rows.append(
            {
                "index": index,
                "key": key,
                "input_glb_path": str(glb_path),
                "out_mp4": str(out_mp4),
                "status": status,
                "seconds": round(time.time() - t0, 3),
                "error": error,
            }
        )

    manifest = args.output_root / "render_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "key", "input_glb_path", "out_mp4", "status", "seconds", "error"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    summary = {
        "input_root": str(args.input_root),
        "output_root": str(args.output_root),
        "layout": args.layout,
        "selected": len(items),
        "rendered": rendered,
        "skipped_existing_readable": skipped,
        "failed": failed,
        "manifest": str(manifest),
    }
    (args.output_root / "render_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
