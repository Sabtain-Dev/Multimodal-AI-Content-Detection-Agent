
"""Shared AEGIS model loading and deterministic video inference."""

import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch


MODEL4_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL4_DIR.parents[2]

CHECKPOINT_PATH = MODEL4_DIR / "checkpoints" / "checkpoint_best.pt"

VENDOR_DIR = MODEL4_DIR / "vendor" / "aegis"
BRANCH_DIR = VENDOR_DIR / "branches"
UTILS_DIR = VENDOR_DIR / "utils"

# The vendored upstream modules import each other by module name.
for directory in (str(BRANCH_DIR), str(UTILS_DIR)):
    if directory not in sys.path:
        sys.path.insert(0, directory)

from detector_model import VideoForensicsDetector
from video_io import load_video


N_FRAMES = 16
N_SEMANTIC = 8
FRAME_HEIGHT = 224
FRAME_WIDTH = 224
TARGET_DURATION = 4.0

THRESHOLD = 0.5

PROBABILITY_KEYS = [
    "ai_probability",
    "pixel_prob",
    "motion_prob",
    "consistency_prob",
    "pixel_motion_prob",
    "pixel_consistency_prob",
    "motion_consistency_prob",
]

LOGIT_KEYS = [
    "ai_logit",
    "pixel_logit",
    "motion_logit",
    "consistency_logit",
    "pixel_motion_logit",
    "pixel_consistency_logit",
    "motion_consistency_logit",
]

DIAGNOSTIC_KEYS = [
    "disagreement",
    "smoothness",
    "speed_mean",
    "jerk_mean",
    "frame_scores",
    "attention",
]


def resolve_device(device_name="auto"):
    """Resolve and validate the requested execution device."""

    if device_name == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    device = torch.device(device_name)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but CUDA is unavailable."
        )

    if device.type not in ("cpu", "cuda"):
        raise ValueError(
            f"Unsupported device: {device}. Use cpu, cuda, or auto."
        )

    return device


def load_aegis_model(device):
    """Load the official Phase 2 checkpoint into the AEGIS model."""

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    print(f"Loading AEGIS checkpoint: {CHECKPOINT_PATH}")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary.")

    if "model_state" not in checkpoint:
        raise KeyError("Checkpoint does not contain model_state.")

    model = VideoForensicsDetector(
        pixel_output_dim=512,
        motion_output_dim=512,
        consistency_output_dim=256,
        freeze_dino=True,
    )

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )

    epoch = checkpoint.get("epoch", "unknown")
    metrics = checkpoint.get("metrics", {})

    del checkpoint
    gc.collect()

    model = model.to(device)
    model.eval()

    print(f"Checkpoint epoch: {epoch}")

    if isinstance(metrics, dict):
        print(f"Checkpoint metrics: {metrics}")

    print(f"Model device: {device}")
    print("[PASS] AEGIS model loaded.")

    return model


def to_python(value):
    """Convert model outputs recursively into JSON-compatible values."""

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()

        if value.numel() == 1:
            return value.item()

        return value.tolist()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, dict):
        return {
            str(key): to_python(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [to_python(item) for item in value]

    if isinstance(value, np.generic):
        return value.item()

    return value


def extract_scalar(outputs, key):
    """Extract one finite scalar from a model output."""

    if key not in outputs:
        raise KeyError(f"Required model output is missing: {key}")

    value = outputs[key]

    if not isinstance(value, torch.Tensor):
        raise TypeError(
            f"Expected tensor for output '{key}', "
            f"received {type(value).__name__}."
        )

    if value.numel() != 1:
        raise ValueError(
            f"Expected one value for '{key}', got shape {tuple(value.shape)}."
        )

    result = float(value.detach().cpu().item())

    if not np.isfinite(result):
        raise ValueError(f"Non-finite model output: {key}={result}")

    return result


def analyze_video(video_path, model, device):
    """
    Preprocess and analyze one video.

    Returns a record containing metadata, timing, and all model outputs.
    """

    video_path = Path(video_path)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    total_start = time.perf_counter()

    # -------------------------------------------------
    # Deterministic video preprocessing
    # -------------------------------------------------

    preprocessing_start = time.perf_counter()

    bundle = load_video(
        video_path=str(video_path),
        n_frames=N_FRAMES,
        n_semantic=N_SEMANTIC,
        height=FRAME_HEIGHT,
        width=FRAME_WIDTH,
        sampling="window",
        target_dur=TARGET_DURATION,
        random_start=False,
        quality_filter=True,
    )

    frames = bundle.frames_all.unsqueeze(0).to(device)

    preprocessing_sec = time.perf_counter() - preprocessing_start

    expected_shape = (1, N_FRAMES, 3, FRAME_HEIGHT, FRAME_WIDTH)

    if tuple(frames.shape) != expected_shape:
        raise ValueError(
            f"Unexpected model input shape: {tuple(frames.shape)}"
        )

    # -------------------------------------------------
    # Model inference
    # -------------------------------------------------

    inference_start = time.perf_counter()

    with torch.inference_mode():
        outputs = model(frames)

    inference_sec = time.perf_counter() - inference_start

    if not isinstance(outputs, dict):
        raise TypeError("AEGIS model must return a dictionary.")

    for key in PROBABILITY_KEYS:
        probability = extract_scalar(outputs, key)

        if not 0.0 <= probability <= 1.0:
            raise ValueError(
                f"Probability outside [0, 1]: {key}={probability}"
            )

    # Verify all required scalar outputs.
    scalar_outputs = {}

    for key in PROBABILITY_KEYS + LOGIT_KEYS + [
        "disagreement",
        "smoothness",
        "speed_mean",
        "jerk_mean",
    ]:
        scalar_outputs[key] = extract_scalar(outputs, key)

    # Keep every original output, including frame-level diagnostics.
    converted_outputs = to_python(outputs)

    total_sec = time.perf_counter() - total_start

    return {
        "video_path": str(video_path.resolve()),
        "filename": video_path.name,
        "total_frames": int(bundle.total_frames),
        "fps": float(bundle.fps),
        "duration_sec": float(bundle.duration),
        "width": int(bundle.resolution[0]),
        "height": int(bundle.resolution[1]),
        "preprocessing_sec": preprocessing_sec,
        "inference_sec": inference_sec,
        "total_sec": total_sec,
        "model_outputs": converted_outputs,
    }