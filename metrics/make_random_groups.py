#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path


SMOKE_PROMPT = "SMOKE_TEST_RANDOM_GROUP_DO_NOT_REPORT"
SMOKE_NOTE = "Randomly grouped existing videos; not valid prompt-conditioned multimodality."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create random video groups for smoke testing only.")
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-prompts", type=int, default=5)
    parser.add_argument("--samples-per-prompt", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", default="symlink", choices=["symlink", "copy"])
    parser.add_argument("--video-exts", default=".mp4,.mov,.avi,.mkv")
    return parser.parse_args()


def parse_exts(value: str) -> set[str]:
    return {("." + x.strip().lower().lstrip(".")) for x in value.split(",") if x.strip()}


def main() -> None:
    args = parse_args()
    exts = parse_exts(args.video_exts)
    videos = sorted(p.resolve() for p in args.video_root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    needed = args.num_prompts * args.samples_per_prompt
    if len(videos) < needed:
        raise RuntimeError(f"Need {needed} videos, found {len(videos)}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    grouped_root = args.out_dir / "grouped_videos"
    selected = random.Random(args.seed).sample(videos, needed)

    rows = []
    idx = 0
    for prompt_idx in range(args.num_prompts):
        prompt_id = f"smoke_prompt_{prompt_idx:03d}"
        for sample_idx in range(args.samples_per_prompt):
            src = selected[idx]
            idx += 1
            sample_id = f"seed_{sample_idx:03d}"
            dst = grouped_root / prompt_id / f"{sample_id}{src.suffix.lower()}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if args.mode == "symlink":
                dst.symlink_to(src)
            else:
                shutil.copy2(src, dst)
            rows.append(
                {
                    "prompt_id": prompt_id,
                    "sample_id": sample_id,
                    "source_video_path": str(src),
                    "grouped_video_path": str(dst),
                    "synthetic_prompt": SMOKE_PROMPT,
                    "note": SMOKE_NOTE,
                }
            )

    with (args.out_dir / "random_group_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["prompt_id", "sample_id", "source_video_path", "grouped_video_path", "synthetic_prompt", "note"])
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "README_SMOKE_TEST.md").write_text(
        "# Random Group Smoke Test\n\n"
        "This is only for code plumbing. It is not valid prompt-conditioned multimodality and must not be reported.\n\n"
        f"Synthetic prompt marker: `{SMOKE_PROMPT}`\n",
        encoding="utf-8",
    )
    print(f"grouped videos: {grouped_root}")
    print("WARNING: random groups are smoke-test only and are not reportable.")


if __name__ == "__main__":
    main()
