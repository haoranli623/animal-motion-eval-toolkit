#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from common import choose_device, collect_videos, cosine_distance, l2_normalize, load_clip_model, sample_frames, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute video-only CLIP image diversity.")
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--clip-model", required=True, help="Local CLIP checkpoint path.")
    parser.add_argument("--dataset-name", default="dataset")
    parser.add_argument("--layout", default="auto", choices=["auto", "rf_model", "flat"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--frame-sampling", default="all", help="'all' or 'uniform:N'")
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def summarize(values: list[float]) -> dict[str, float | None]:
    import numpy as np

    if not values:
        return {"mean": None, "std": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float32)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)), "min": float(arr.min()), "max": float(arr.max())}


def main() -> None:
    args = parse_args()
    import numpy as np
    import torch
    from PIL import Image
    from tqdm import tqdm

    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = [args.out_dir / "per_video_diversity.csv", args.out_dir / "summary.csv", args.out_dir / "summary.json"]
    if not args.overwrite and any(p.exists() for p in outputs):
        raise RuntimeError("Output files already exist. Use --overwrite to replace them.")

    videos = collect_videos(args.video_root, args.layout)
    if args.max_videos is not None:
        videos = videos[: max(0, args.max_videos)]
    if not videos:
        raise RuntimeError(f"No videos found under {args.video_root}")

    device = choose_device(args.device)
    model, preprocess, _clip = load_clip_model(args.clip_model, device)
    rows: list[dict] = []
    failures: list[dict] = []
    video_embs: list[np.ndarray] = []
    intra_values: list[float] = []
    mean_cos_values: list[float] = []
    frame_counts: list[int] = []

    for key, video_path in tqdm(videos, desc=args.dataset_name, ncols=100):
        try:
            frames = sample_frames(video_path, args.frame_sampling)
            tensors = [preprocess(Image.fromarray(frame)) for frame in frames]
            feats = []
            with torch.no_grad():
                for start in range(0, len(tensors), args.batch_size):
                    batch = torch.stack(tensors[start : start + args.batch_size]).to(device)
                    f = model.encode_image(batch)
                    f = f / f.norm(dim=-1, keepdim=True)
                    feats.append(f.cpu().numpy().astype(np.float32))
            frame_feats = np.concatenate(feats, axis=0)
            if len(frame_feats) >= 2:
                cos = np.sum(frame_feats[:-1] * frame_feats[1:], axis=1)
                mean_cos = float(np.mean(cos))
                intra = float(np.mean(1.0 - cos))
                intra_values.append(intra)
                mean_cos_values.append(mean_cos)
            else:
                intra = math.nan
                mean_cos = math.nan
            video_emb = l2_normalize(frame_feats.mean(axis=0))
            video_embs.append(video_emb)
            frame_counts.append(len(frame_feats))
            rows.append(
                {
                    "dataset": args.dataset_name,
                    "key": key,
                    "video_path": str(video_path),
                    "num_frames": len(frame_feats),
                    "intra_diversity": intra,
                    "mean_frame_cosine": mean_cos,
                }
            )
        except Exception as exc:
            failures.append({"key": key, "video_path": str(video_path), "error": f"{type(exc).__name__}: {exc}"})

    inter_values = [cosine_distance(video_embs[i], video_embs[j]) for i in range(len(video_embs)) for j in range(i + 1, len(video_embs))]
    inter_video = float(np.mean(inter_values)) if inter_values else math.nan
    intra_stats = summarize(intra_values)
    cos_stats = summarize(mean_cos_values)
    summary = {
        "dataset": args.dataset_name,
        "video_root": str(args.video_root),
        "layout": args.layout,
        "clip_model": str(args.clip_model),
        "device": str(device),
        "frame_sampling": args.frame_sampling,
        "num_videos_total": len(videos),
        "num_videos_success": len(rows),
        "num_videos_failed": len(failures),
        "inter_video_diversity": inter_video,
        "intra_mean": intra_stats["mean"],
        "intra_std": intra_stats["std"],
        "intra_min": intra_stats["min"],
        "intra_max": intra_stats["max"],
        "mean_frame_cosine_mean": cos_stats["mean"],
        "mean_num_frames": float(np.mean(frame_counts)) if frame_counts else math.nan,
    }
    write_csv(args.out_dir / "per_video_diversity.csv", rows, ["dataset", "key", "video_path", "num_frames", "intra_diversity", "mean_frame_cosine"])
    write_csv(args.out_dir / "summary.csv", [summary], summary.keys())
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if failures:
        (args.out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
