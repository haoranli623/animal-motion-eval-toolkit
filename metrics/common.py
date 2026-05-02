from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable


VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def read_prompts_tsv(path: Path) -> dict[str, str]:
    prompts: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                raise ValueError(f"Bad TSV row at {path}:{lineno}; expected id<TAB>prompt")
            key = parts[0].strip()
            prompt = "\t".join(parts[1:]).strip()
            if not key or not prompt:
                raise ValueError(f"Empty id or prompt at {path}:{lineno}")
            if key in prompts:
                raise ValueError(f"Duplicate prompt id {key!r} at {path}:{lineno}")
            prompts[key] = prompt
    return prompts


def infer_key(video_path: Path, layout: str) -> str:
    if layout == "rf_model":
        if video_path.parent.name != "rf_model":
            raise ValueError(f"Expected parent folder named rf_model: {video_path}")
        return video_path.parent.parent.name
    if layout == "flat":
        return video_path.stem
    if layout == "auto":
        return video_path.parent.parent.name if video_path.parent.name == "rf_model" else video_path.stem
    raise ValueError(f"Unknown layout: {layout}")


def collect_videos(root: Path, layout: str = "auto") -> list[tuple[str, Path]]:
    if not root.exists():
        raise FileNotFoundError(root)
    rows: list[tuple[str, Path]] = []
    seen: dict[str, Path] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS):
        if layout == "rf_model" and path.parent.name != "rf_model":
            continue
        key = infer_key(path, layout)
        if key in seen:
            raise RuntimeError(f"Duplicate video key {key!r}: {seen[key]} and {path}")
        seen[key] = path
        rows.append((key, path))
    return rows


def validate_video(path: Path) -> bool:
    import cv2

    if not path.exists() or path.stat().st_size <= 0:
        return False
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    return bool(ok and frame is not None)


def parse_frame_sampling(value: str) -> int | None:
    if value == "all":
        return None
    if value.startswith("uniform:"):
        n = int(value.split(":", 1)[1])
        if n <= 0:
            raise ValueError("uniform frame count must be positive")
        return n
    raise ValueError("frame sampling must be 'all' or 'uniform:N'")


def sample_frames(video_path: Path, frame_sampling: str = "all") -> list[np.ndarray]:
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    target = parse_frame_sampling(frame_sampling)
    frames: list[np.ndarray] = []
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if target is None:
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    elif frame_count > 0:
        indices = np.linspace(0, max(0, frame_count - 1), num=target)
        for idx in sorted(set(int(round(x)) for x in indices)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame_bgr = cap.read()
            if ok and frame_bgr is not None:
                frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    else:
        all_frames = []
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            all_frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if all_frames:
            indices = np.linspace(0, len(all_frames) - 1, num=min(target, len(all_frames)))
            frames = [all_frames[int(round(x))] for x in indices]

    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from video: {video_path}")
    return frames if target is None else frames[:target]


def choose_device(device_arg: str) -> torch.device:
    import torch

    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_clip_model(clip_model: str, device: torch.device):
    model_path = Path(clip_model)
    if not model_path.exists():
        raise FileNotFoundError(
            f"CLIP checkpoint not found: {clip_model}. Provide a local checkpoint path; no download is attempted."
        )
    try:
        import clip  # type: ignore
    except Exception as exc:
        raise RuntimeError("Could not import OpenAI CLIP package (`import clip`).") from exc
    model, preprocess = clip.load(str(model_path), device=device)
    model.eval()
    return model, preprocess, clip


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    import numpy as np

    norm = float(np.linalg.norm(vec))
    if norm <= 0 or not math.isfinite(norm):
        raise RuntimeError("Embedding norm is zero or non-finite")
    return (vec / norm).astype(np.float32)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    sim = float(sum(float(x) * float(y) for x, y in zip(a, b)))
    sim = max(-1.0, min(1.0, sim))
    return 1.0 - sim


def write_csv(path: Path, rows: list[dict], fieldnames: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
