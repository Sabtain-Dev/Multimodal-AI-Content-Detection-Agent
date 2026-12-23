
"""Evaluate AEGIS on the complete AI and human video dataset."""

import argparse
import csv
import json
from pathlib import Path

from scripts.video_detector.model_4.inference_utils import (
    PROJECT_ROOT,
    PROBABILITY_KEYS,
    LOGIT_KEYS,
    THRESHOLD,
    analyze_video,
    load_aegis_model,
    resolve_device,
)


AI_DIR = PROJECT_ROOT / "data" / "ai"
HUMAN_DIR = PROJECT_ROOT / "data" / "human"

OUTPUT_DIR = PROJECT_ROOT / "results"

CSV_PATH = OUTPUT_DIR / "model4_evaluation.csv"
JSON_PATH = OUTPUT_DIR / "model4_evaluation.json"
FAILURES_PATH = OUTPUT_DIR / "model4_failures.csv"

VIDEO_EXTENSIONS = {".mp4"}


def collect_dataset():
    """Collect videos and assign ground-truth labels."""

    records = []

    for directory, label, class_name in (
        (HUMAN_DIR, 0, "HUMAN"),
        (AI_DIR, 1, "AI"),
    ):
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Dataset directory does not exist: {directory}"
            )

        videos = sorted(
            path
            for path in directory.rglob("*")
            if path.is_file()
            and path.suffix.lower() in VIDEO_EXTENSIONS
        )

        if not videos:
            raise RuntimeError(
                f"No supported videos found in {directory}"
            )

        for video in videos:
            records.append({
                "video_path": video,
                "true_label": label,
                "true_class": class_name,
            })

    return records


def write_csv(path, rows, fieldnames):
    """Write a list of dictionaries to CSV."""

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="AEGIS complete dataset evaluation"
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("AEGIS - BATCH DATASET EVALUATION")
    print("=" * 70)

    print(f"Device: {device}")
    print(f"AI directory: {AI_DIR}")
    print(f"Human directory: {HUMAN_DIR}")
    print(f"Threshold: {THRESHOLD}")

    dataset = collect_dataset()

    ai_count = sum(item["true_label"] == 1 for item in dataset)
    human_count = sum(item["true_label"] == 0 for item in dataset)

    print(f"\nTotal videos: {len(dataset)}")
    print(f"AI videos: {ai_count}")
    print(f"Human videos: {human_count}")

    model = load_aegis_model(device)

    results = []
    failures = []

    for index, item in enumerate(dataset, start=1):
        video_path = item["video_path"]

        print(
            f"\n[{index}/{len(dataset)}] "
            f"{item['true_class']}: {video_path.name}"
        )

        try:
            result = analyze_video(video_path, model, device)

            outputs = result["model_outputs"]

            ai_probability = float(outputs["ai_probability"])
            predicted_label = int(ai_probability >= THRESHOLD)

            row = {
                "video_path": result["video_path"],
                "filename": result["filename"],
                "true_label": item["true_label"],
                "true_class": item["true_class"],
                "predicted_label": predicted_label,
                "predicted_class": (
                    "AI" if predicted_label == 1 else "HUMAN"
                ),
                "ai_probability": ai_probability,
                "threshold": THRESHOLD,
                "total_frames": result["total_frames"],
                "fps": result["fps"],
                "duration_sec": result["duration_sec"],
                "width": result["width"],
                "height": result["height"],
                "preprocessing_sec": result["preprocessing_sec"],
                "inference_sec": result["inference_sec"],
                "total_sec": result["total_sec"],
            }

            for key in PROBABILITY_KEYS + LOGIT_KEYS:
                row[key] = float(outputs[key])

            for key in (
                "disagreement",
                "smoothness",
                "speed_mean",
                "jerk_mean",
            ):
                row[key] = float(outputs[key])

            row["frame_scores_json"] = json.dumps(
                outputs["frame_scores"]
            )
            row["attention_json"] = json.dumps(
                outputs["attention"]
            )

            results.append(row)

            print(
                f"  Actual: {item['true_class']} | "
                f"Predicted: {row['predicted_class']} | "
                f"AI score: {ai_probability:.6f}"
            )
            print(f"  Inference: {result['inference_sec']:.3f}s")

        except Exception as exc:
            failure = {
                "video_path": str(video_path),
                "true_class": item["true_class"],
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }

            failures.append(failure)

            print(
                f"  [FAILED] {type(exc).__name__}: {exc}"
            )

    # -------------------------------------------------
    # Save all successful predictions
    # -------------------------------------------------

    fieldnames = [
        "video_path",
        "filename",
        "true_label",
        "true_class",
        "predicted_label",
        "predicted_class",
        "threshold",
        "total_frames",
        "fps",
        "duration_sec",
        "width",
        "height",
        "preprocessing_sec",
        "inference_sec",
        "total_sec",
        *PROBABILITY_KEYS,
        *LOGIT_KEYS,
        "disagreement",
        "smoothness",
        "speed_mean",
        "jerk_mean",
        "frame_scores_json",
        "attention_json",
    ]

    write_csv(CSV_PATH, results, fieldnames)

    with JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    failure_fields = [
        "video_path",
        "true_class",
        "error_type",
        "error_message",
    ]

    write_csv(FAILURES_PATH, failures, failure_fields)

    # -------------------------------------------------
    # Summary
    # -------------------------------------------------

    print("\n" + "=" * 70)
    print("BATCH EVALUATION SUMMARY")
    print("=" * 70)

    print(f"Discovered videos: {len(dataset)}")
    print(f"Successful: {len(results)}")
    print(f"Failed: {len(failures)}")

    if results:
        ai_predictions = sum(
            row["predicted_label"] == 1 for row in results
        )
        human_predictions = len(results) - ai_predictions

        print(f"Predicted AI: {ai_predictions}")
        print(f"Predicted human: {human_predictions}")

    print("\nSaved files:")
    print(f"  CSV: {CSV_PATH}")
    print(f"  JSON: {JSON_PATH}")
    print(f"  Failures: {FAILURES_PATH}")

    if failures:
        print(
            "\n[WARNING] Some videos failed. "
            "Resolve failures before treating metrics as complete."
        )
        raise SystemExit(1)

    print("\n[PASS] All discovered videos evaluated successfully.")


if __name__ == "__main__":
    main()