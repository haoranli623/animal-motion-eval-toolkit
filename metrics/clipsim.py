#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from common import choose_device, collect_videos, load_clip_model, read_prompts_tsv, sample_frames, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute CLIPSim / CLIP-T for rendered videos.")
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--prompts-tsv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--clip-model", required=True, help="Local CLIP checkpoint path.")
    parser.add_argument("--dataset-name", default="dataset")
    parser.add_argument("--layout", default="auto", choices=["auto", "rf_model", "flat"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--frame-sampling", default="all", help="'all' or 'uniform:N'")
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--allow-mismatch", action="store_true")
    parser.add_argument("--write-frame-scores", action="store_true")
    return parser.parse_args()


def summarize(values: list[float]) -> dict:
    import numpy as np

    if not values:
        return {"num_videos": 0, "mean": None, "std": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float32)
    return {
        "num_videos": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main() -> None:
    args = parse_args()
    import numpy as np
    import torch
    from PIL import Image
    from tqdm import tqdm

    args.out_dir.mkdir(parents=True, exist_ok=True)

    prompts = read_prompts_tsv(args.prompts_tsv)
    video_map = dict(collect_videos(args.video_root, args.layout))
    video_keys = set(video_map)
    prompt_keys = set(prompts)
    missing_prompts = sorted(video_keys - prompt_keys)
    extra_prompts = sorted(prompt_keys - video_keys)
    if (missing_prompts or extra_prompts) and not args.allow_mismatch:
        raise RuntimeError(
            f"Prompt/video mismatch: missing_prompts={len(missing_prompts)}, "
            f"extra_prompts={len(extra_prompts)}. Use --allow-mismatch to evaluate matched keys only."
        )

    keys = sorted(video_keys & prompt_keys)
    if args.max_videos is not None:
        keys = keys[: max(0, args.max_videos)]
    if not keys:
        raise RuntimeError("No matched videos selected for evaluation.")

    device = choose_device(args.device)
    model, preprocess, clip = load_clip_model(args.clip_model, device)
    text_cache: dict[str, torch.Tensor] = {}

    rows: list[dict] = []
    failures: list[dict] = []
    scores: list[float] = []
    frame_counts: list[int] = []

    for key in tqdm(keys, desc=args.dataset_name, ncols=100):
        video_path = video_map[key]
        prompt = prompts[key]
        try:
            frames = sample_frames(video_path, args.frame_sampling)
            if prompt not in text_cache:
                with torch.no_grad():
                    tokens = clip.tokenize([prompt], truncate=True).to(device)
                    text = model.encode_text(tokens)
                    text_cache[prompt] = text / text.norm(dim=-1, keepdim=True)
            transformed = [preprocess(Image.fromarray(frame)) for frame in frames]
            frame_scores: list[float] = []
            with torch.no_grad():
                for start in range(0, len(transformed), args.batch_size):
                    batch = torch.stack(transformed[start : start + args.batch_size]).to(device)
                    image = model.encode_image(batch)
                    image = image / image.norm(dim=-1, keepdim=True)
                    frame_scores.extend((image @ text_cache[prompt].T).squeeze(1).cpu().numpy().tolist())
            score = float(np.mean(frame_scores))
            row = {
                "dataset": args.dataset_name,
                "key": key,
                "video_path": str(video_path),
                "num_frames": len(frames),
                "clip_t_score": score,
                "prompt": prompt,
            }
            if args.write_frame_scores:
                row["frame_scores"] = json.dumps(frame_scores)
            rows.append(row)
            scores.append(score)
            frame_counts.append(len(frames))
        except Exception as exc:
            failures.append({"key": key, "video_path": str(video_path), "error": f"{type(exc).__name__}: {exc}"})

    fieldnames = ["dataset", "key", "video_path", "num_frames", "clip_t_score", "prompt"]
    if args.write_frame_scores:
        fieldnames.append("frame_scores")
    write_csv(args.out_dir / "per_video_scores.csv", rows, fieldnames)

    summary = {
        "dataset": args.dataset_name,
        "video_root": str(args.video_root),
        "prompts_tsv": str(args.prompts_tsv),
        "layout": args.layout,
        "clip_model": str(args.clip_model),
        "device": str(device),
        "frame_sampling": args.frame_sampling,
        "videos_total": len(video_map),
        "prompts_total": len(prompts),
        "matched": len(video_keys & prompt_keys),
        "selected": len(keys),
        "success": len(rows),
        "failed": len(failures),
        "missing_prompts": len(missing_prompts),
        "extra_prompts": len(extra_prompts),
        "mean_num_frames": float(np.mean(frame_counts)) if frame_counts else math.nan,
        **summarize(scores),
    }
    write_csv(args.out_dir / "summary.csv", [summary], summary.keys())
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if failures:
        (args.out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
