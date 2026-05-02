#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from common import choose_device, cosine_distance, l2_normalize, load_clip_model, sample_frames, write_csv


IMPORTANT_WARNING = (
    "Real multimodality requires same model + same prompt + multiple seeds/videos. "
    "Random grouping is only a smoke test and is not reportable."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute prompt-conditioned video multimodality.")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--encoder", default="pixel_hist", choices=["clip_vitl14", "pixel_hist"])
    parser.add_argument("--clip-model", default=None, help="Required for --encoder clip_vitl14.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--frames-per-video", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--min-samples-per-prompt", type=int, default=2)
    parser.add_argument("--run-type", default="real_grouped_samples", choices=["real_grouped_samples", "smoke_test_random_groups"])
    return parser.parse_args()


def collect_grouped(input_root: Path) -> list[dict]:
    if not input_root.exists():
        raise FileNotFoundError(input_root)
    records = []
    for prompt_dir in sorted(p for p in input_root.iterdir() if p.is_dir()):
        for video in sorted(p for p in prompt_dir.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}):
            records.append({"prompt_id": prompt_dir.name, "sample_id": video.stem, "video_path": video})
    return records


def pixel_hist_embedding(frames: list[np.ndarray], bins: int = 16) -> np.ndarray:
    import numpy as np

    hists = []
    for frame in frames:
        parts = []
        for channel in range(3):
            hist, _ = np.histogram(frame[:, :, channel], bins=bins, range=(0, 256), density=False)
            hist = hist.astype(np.float32)
            total = float(hist.sum())
            parts.append(hist / total if total > 0 else hist)
        hists.append(np.concatenate(parts))
    return l2_normalize(np.stack(hists).mean(axis=0))


def main() -> None:
    args = parse_args()
    import numpy as np
    import torch
    from PIL import Image
    from tqdm import tqdm

    if args.frames_per_video <= 0:
        raise ValueError("--frames-per-video must be positive")
    if args.min_samples_per_prompt < 2:
        raise ValueError("--min-samples-per-prompt must be at least 2")
    if args.encoder == "clip_vitl14" and not args.clip_model:
        raise ValueError("--clip-model is required for --encoder clip_vitl14")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = collect_grouped(args.input_root)
    frame_sampling = f"uniform:{args.frames_per_video}"

    device = choose_device(args.device)
    model = preprocess = None
    if args.encoder == "clip_vitl14":
        model, preprocess, _clip = load_clip_model(str(args.clip_model), device)

    encoded = []
    for rec in tqdm(records, desc="encoding videos", ncols=100):
        try:
            frames = sample_frames(rec["video_path"], frame_sampling)
            if args.encoder == "pixel_hist":
                emb = pixel_hist_embedding(frames)
            else:
                assert model is not None and preprocess is not None
                tensors = [preprocess(Image.fromarray(frame)) for frame in frames]
                feats = []
                with torch.no_grad():
                    for start in range(0, len(tensors), args.batch_size):
                        batch = torch.stack(tensors[start : start + args.batch_size]).to(device)
                        f = model.encode_image(batch)
                        f = f / f.norm(dim=-1, keepdim=True)
                        feats.append(f.cpu().numpy().astype(np.float32))
                emb = l2_normalize(np.concatenate(feats, axis=0).mean(axis=0))
            encoded.append({**rec, "embedding": emb, "num_frames_used": len(frames), "status": "ok", "error": ""})
        except Exception as exc:
            encoded.append({**rec, "embedding": None, "num_frames_used": 0, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})

    per_video = [
        {
            "prompt_id": e["prompt_id"],
            "sample_id": e["sample_id"],
            "video_path": str(e["video_path"]),
            "num_frames_used": e["num_frames_used"],
            "encoder": args.encoder,
            "status": e["status"],
            "error": e["error"],
        }
        for e in encoded
    ]

    by_prompt: dict[str, list[dict]] = {}
    for item in encoded:
        by_prompt.setdefault(item["prompt_id"], []).append(item)

    pair_rows = []
    prompt_rows = []
    warnings = []
    dist_counter: Counter = Counter()
    for prompt_id in sorted(by_prompt):
        ok_items = [x for x in by_prompt[prompt_id] if x["status"] == "ok" and x["embedding"] is not None]
        if len(ok_items) < args.min_samples_per_prompt:
            warnings.append(f"Skipped {prompt_id}: {len(ok_items)} valid videos < {args.min_samples_per_prompt}")
            continue
        dist_counter[len(ok_items)] += 1
        distances = []
        for i in range(len(ok_items)):
            for j in range(i + 1, len(ok_items)):
                a = ok_items[i]
                b = ok_items[j]
                dist = cosine_distance(a["embedding"], b["embedding"])
                distances.append(dist)
                pair_rows.append(
                    {
                        "prompt_id": prompt_id,
                        "sample_a": a["sample_id"],
                        "sample_b": b["sample_id"],
                        "video_a": str(a["video_path"]),
                        "video_b": str(b["video_path"]),
                        "cosine_similarity": 1.0 - dist,
                        "cosine_distance": dist,
                    }
                )
        arr = np.asarray(distances, dtype=np.float32)
        prompt_rows.append(
            {
                "prompt_id": prompt_id,
                "num_samples": len(ok_items),
                "num_pairs": len(distances),
                "mean_pairwise_distance": float(arr.mean()) if len(arr) else math.nan,
                "std_pairwise_distance": float(arr.std(ddof=0)) if len(arr) else math.nan,
                "min_pairwise_distance": float(arr.min()) if len(arr) else math.nan,
                "max_pairwise_distance": float(arr.max()) if len(arr) else math.nan,
            }
        )

    prompt_values = np.asarray([r["mean_pairwise_distance"] for r in prompt_rows], dtype=np.float32)
    summary = {
        "run_type": args.run_type,
        "input_root": str(args.input_root),
        "encoder": args.encoder,
        "frames_per_video": args.frames_per_video,
        "num_prompt_groups_total": len(by_prompt),
        "num_prompt_groups_valid": len(prompt_rows),
        "num_prompt_groups_skipped": len(by_prompt) - len(prompt_rows),
        "num_videos_total": len(records),
        "num_videos_failed": sum(1 for e in encoded if e["status"] != "ok"),
        "samples_per_prompt_distribution": {str(k): int(v) for k, v in sorted(dist_counter.items())},
        "mean_multimodality": float(prompt_values.mean()) if len(prompt_values) else None,
        "std_multimodality": float(prompt_values.std(ddof=0)) if len(prompt_values) else None,
        "important_warning": IMPORTANT_WARNING,
        "warnings": warnings,
    }

    write_csv(args.out_dir / "per_video_embeddings_info.csv", per_video, ["prompt_id", "sample_id", "video_path", "num_frames_used", "encoder", "status", "error"])
    write_csv(args.out_dir / "per_pair_distances.csv", pair_rows, ["prompt_id", "sample_a", "sample_b", "video_a", "video_b", "cosine_similarity", "cosine_distance"])
    write_csv(args.out_dir / "per_prompt_multimodality.csv", prompt_rows, ["prompt_id", "num_samples", "num_pairs", "mean_pairwise_distance", "std_pairwise_distance", "min_pairwise_distance", "max_pairwise_distance"])
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    warning_lines = "\n".join(f"- {w}" for w in warnings) if warnings else "- None"
    (args.out_dir / "report.md").write_text(
        f"# Multimodality Report\n\n"
        f"- Mean multimodality: `{summary['mean_multimodality']}`\n"
        f"- Valid prompt groups: `{summary['num_prompt_groups_valid']}`\n"
        f"- Videos failed: `{summary['num_videos_failed']}`\n\n"
        f"## Warnings\n\n{warning_lines}\n\n{IMPORTANT_WARNING}\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
