
"""Run fresh independent validation inference for all four video models."""

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from decord import VideoReader, cpu
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results" / "validation"
MANIFEST_PATH = RESULTS_DIR / "validation_manifest.csv"
OUTPUT_DIR = RESULTS_DIR / "independent_inference"

MODEL2_ID = "buildborderless/CommunityForensics-DeepfakeDet-ViT"
MODEL2_FRAMES = 8
MODEL2_THRESHOLD = 0.4

NORMALIZED_COLUMNS = [
    "model",
    "video_id",
    "video_path",
    "true_label",
    "predicted_label",
    "ai_score",
    "status",
]

MODEL_NAMES = {
    "model_1": "Model 1 - VideoMAE",
    "model_2": "Model 2 - CommunityForensics",
    "model_3": "Model 3 - VideoMAE-K400 + V-PVP",
    "model_4": "Model 4 - AEGIS",
}


def normalize_model1_label(value):
    """Map the existing Model 1 label to AI or HUMAN."""
    label = str(value).strip().lower()

    if label in {"ai", "fake", "synthetic", "ai-generated"}:
        return "AI"

    if label in {"human", "real", "authentic"}:
        return "HUMAN"

    if "fake" in label or "synthetic" in label:
        return "AI"

    if "human" in label or "real" in label:
        return "HUMAN"

    raise ValueError(
        f"Unrecognized Model 1 prediction label: {value!r}"
    )


def load_manifest():
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Validation manifest not found: {MANIFEST_PATH}"
        )

    df = pd.read_csv(MANIFEST_PATH)

    required = {
        "video_id",
        "video_path",
        "true_label",
        "sha256",
        "status",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Manifest missing required columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Validation manifest is empty.")

    if df["video_id"].duplicated().any():
        raise ValueError("Duplicate video IDs in manifest.")

    if df["sha256"].duplicated().any():
        raise ValueError("Duplicate hashes in manifest.")

    df["true_label"] = (
        df["true_label"].astype(str).str.upper()
    )

    if not set(df["true_label"]).issubset({"AI", "HUMAN"}):
        raise ValueError("Manifest contains invalid labels.")

    counts = df["true_label"].value_counts().to_dict()

    if counts.get("AI", 0) != 19 or counts.get("HUMAN", 0) != 20:
        raise ValueError(
            "Unexpected validation class distribution. "
            f"Expected AI=19 and HUMAN=20, got {counts}."
        )

    for path in df["video_path"]:
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"Manifest video does not exist: {path}"
            )

    return df


def make_record(model_name, item, prediction, score=None, status="SUCCESS", error=""):
    return {
        "model": model_name,
        "video_id": item["video_id"],
        "video_path": item["video_path"],
        "true_label": item["true_label"],
        "predicted_label": prediction,
        "ai_score": score,
        "status": status,
        "error": error,
    }


def save_model_results(model_key, rows):
    path = OUTPUT_DIR / f"{model_key}_predictions.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Saved: {path}")


def run_model1(manifest):
    from src.detectors.video import VideoDetectorModel

    print("\n" + "=" * 72)
    print("MODEL 1 - VideoMAE")
    print("=" * 72)

    detector = VideoDetectorModel()
    rows = []

    for index, item in enumerate(manifest.to_dict("records"), 1):
        print(f"[{index}/{len(manifest)}] {item['video_id']}")

        try:
            result = detector.predict(item["video_path"])
            prediction = normalize_model1_label(result["label"])

            rows.append(
                make_record(
                    MODEL_NAMES["model_1"],
                    item,
                    prediction,
                )
            )
            print(f"  Predicted: {prediction}")

        except Exception as exc:
            rows.append(
                make_record(
                    MODEL_NAMES["model_1"],
                    item,
                    "ERROR",
                    status="FAILED",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            print(f"  FAILED: {exc}")

    save_model_results("model_1", rows)
    del detector
    gc.collect()
    return rows


def get_model2_frames(video_path):
    reader = VideoReader(str(video_path), ctx=cpu(0))

    if len(reader) == 0:
        raise ValueError("Video contains no readable frames.")

    indices = np.linspace(
        0,
        len(reader) - 1,
        min(MODEL2_FRAMES, len(reader)),
    ).astype(int)

    frames = reader.get_batch(indices).asnumpy()

    return [
        Image.fromarray(frame).convert("RGB")
        for frame in frames
    ]


def run_model2(manifest):
    print("\n" + "=" * 72)
    print("MODEL 2 - CommunityForensics")
    print("=" * 72)

    processor = AutoImageProcessor.from_pretrained(MODEL2_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL2_ID)
    model.eval()

    rows = []

    for index, item in enumerate(manifest.to_dict("records"), 1):
        print(f"[{index}/{len(manifest)}] {item['video_id']}")

        try:
            frames = get_model2_frames(item["video_path"])
            inputs = processor(images=frames, return_tensors="pt")

            with torch.inference_mode():
                logits = model(**inputs).logits

            if logits.shape[-1] == 1:
                score = torch.sigmoid(logits).mean().item()
            else:
                probabilities = torch.softmax(logits, dim=-1)
                labels = model.config.id2label

                fake_ids = [
                    int(key)
                    for key, label in labels.items()
                    if "fake" in str(label).lower()
                ]

                fake_id = fake_ids[0] if fake_ids else logits.shape[-1] - 1
                score = probabilities[:, fake_id].mean().item()

            prediction = (
                "AI" if score >= MODEL2_THRESHOLD else "HUMAN"
            )

            # Deliberately do not put this score in ai_score:
            # Model 2's score semantics have not been verified
            # as a calibrated AI probability.
            rows.append(
                make_record(
                    MODEL_NAMES["model_2"],
                    item,
                    prediction,
                )
            )

            print(
                f"  Predicted: {prediction} "
                f"(decision score={score:.6f})"
            )

        except Exception as exc:
            rows.append(
                make_record(
                    MODEL_NAMES["model_2"],
                    item,
                    "ERROR",
                    status="FAILED",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            print(f"  FAILED: {exc}")

    save_model_results("model_2", rows)
    del model, processor
    gc.collect()
    return rows


def run_model3(manifest):
    from scripts.video_detector.model_3.evaluate_model3 import (
        load_model,
        predict_video,
        THRESHOLD,
    )

    print("\n" + "=" * 72)
    print("MODEL 3 - VideoMAE-K400 + V-PVP")
    print("=" * 72)

    backbone, head = load_model()
    rows = []

    for index, item in enumerate(manifest.to_dict("records"), 1):
        print(f"[{index}/{len(manifest)}] {item['video_id']}")

        try:
            score, prediction = predict_video(
                item["video_path"],
                backbone,
                head,
            )

            score = float(score)

            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"AI probability outside [0, 1]: {score}"
                )

            expected = "AI" if score >= THRESHOLD else "HUMAN"

            if prediction != expected:
                raise ValueError(
                    "Model 3 prediction disagrees with its "
                    "documented threshold."
                )

            rows.append(
                make_record(
                    MODEL_NAMES["model_3"],
                    item,
                    prediction,
                    score=score,
                )
            )

            print(
                f"  Predicted: {prediction} "
                f"(AI probability={score:.6f})"
            )

        except Exception as exc:
            rows.append(
                make_record(
                    MODEL_NAMES["model_3"],
                    item,
                    "ERROR",
                    status="FAILED",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            print(f"  FAILED: {exc}")

    save_model_results("model_3", rows)
    del backbone, head
    gc.collect()
    return rows


def run_model4(manifest):
    from scripts.video_detector.model_4.inference_utils import (
        THRESHOLD,
        analyze_video,
        load_aegis_model,
        resolve_device,
    )

    print("\n" + "=" * 72)
    print("MODEL 4 - AEGIS")
    print("=" * 72)

    device = resolve_device("auto")
    model = load_aegis_model(device)
    rows = []

    for index, item in enumerate(manifest.to_dict("records"), 1):
        print(f"[{index}/{len(manifest)}] {item['video_id']}")

        try:
            result = analyze_video(
                item["video_path"],
                model,
                device,
            )

            score = float(
                result["model_outputs"]["ai_probability"]
            )

            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"AEGIS probability outside [0, 1]: {score}"
                )

            prediction = (
                "AI" if score >= THRESHOLD else "HUMAN"
            )

            rows.append(
                make_record(
                    MODEL_NAMES["model_4"],
                    item,
                    prediction,
                    score=score,
                )
            )

            print(
                f"  Predicted: {prediction} "
                f"(AI probability={score:.6f})"
            )

        except Exception as exc:
            rows.append(
                make_record(
                    MODEL_NAMES["model_4"],
                    item,
                    "ERROR",
                    status="FAILED",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            print(f"  FAILED: {exc}")

    save_model_results("model_4", rows)
    del model
    gc.collect()
    return rows


def main():
    start = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()

    print("=" * 72)
    print("INDEPENDENT VALIDATION - FOUR MODEL INFERENCE")
    print("=" * 72)
    print(f"Validation videos: {len(manifest)}")
    print(
        "AI:", int((manifest["true_label"] == "AI").sum()),
        "| HUMAN:", int((manifest["true_label"] == "HUMAN").sum()),
    )
    print("Device: CPU where model implementation specifies CPU; AEGIS auto")

    all_rows = []

    # Run each model independently. A model-level initialization
    # failure stops the pipeline rather than silently skipping it.
    all_rows.extend(run_model1(manifest))
    all_rows.extend(run_model2(manifest))
    all_rows.extend(run_model3(manifest))
    all_rows.extend(run_model4(manifest))

    normalized = pd.DataFrame(all_rows, columns=NORMALIZED_COLUMNS + ["error"])

    normalized_path = RESULTS_DIR / "validation_predictions.csv"
    normalized.to_csv(normalized_path, index=False)

    audit = {
        "dataset": "independent_validation",
        "manifest": str(MANIFEST_PATH),
        "video_count": int(len(manifest)),
        "expected_models": list(MODEL_NAMES.values()),
        "rows_written": int(len(normalized)),
        "models": {},
        "elapsed_seconds": round(time.time() - start, 2),
    }

    for model_name in MODEL_NAMES.values():
        group = normalized[normalized["model"] == model_name]
        successful = group[group["status"] == "SUCCESS"]

        audit["models"][model_name] = {
            "total": int(len(group)),
            "successful": int(len(successful)),
            "failed": int(len(group) - len(successful)),
        }

    audit_path = OUTPUT_DIR / "independent_inference_audit.json"
    audit_path.write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("INDEPENDENT INFERENCE SUMMARY")
    print("=" * 72)

    for model_name, values in audit["models"].items():
        print(
            f"{model_name}: "
            f"{values['successful']}/{values['total']} successful; "
            f"{values['failed']} failed"
        )

    print(f"\nPredictions: {normalized_path}")
    print(f"Audit: {audit_path}")

    if any(
        values["failed"] > 0
        for values in audit["models"].values()
    ):
        raise SystemExit(
            "[STOP] Some model inferences failed. "
            "Resolve failures before evaluation."
        )

    print("\n[PASS] All four models completed independent inference.")


if __name__ == "__main__":
    main()