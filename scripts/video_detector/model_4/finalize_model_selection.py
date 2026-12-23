
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]

VALIDATION_DIR = ROOT / "results" / "validation" / "independent_evaluation"
OUTPUT_DIR = ROOT / "results" / "validation" / "final_model_selection"

METRICS_FILE = VALIDATION_DIR / "independent_metrics.csv"
ERRORS_FILE = VALIDATION_DIR / "model_errors.csv"
VIDEOS_FILE = VALIDATION_DIR / "per_video_validation_analysis.csv"

MODEL_NAMES = [
    "Model 1 - VideoMAE",
    "Model 2 - CommunityForensics",
    "Model 3 - VideoMAE-K400 + V-PVP",
    "Model 4 - AEGIS",
]

# Original evaluation results from the existing 40-video evaluation.
ORIGINAL_METRICS = {
    MODEL_NAMES[0]: {
        "accuracy": 0.625,
        "precision_ai": 0.6471,
        "recall_ai": 0.55,
        "f1_ai": 0.5946,
        "roc_auc": None,
        "tn": 14, "fp": 6, "fn": 9, "tp": 11,
    },
    MODEL_NAMES[1]: {
        "accuracy": 0.60,
        "precision_ai": 1.0,
        "recall_ai": 0.20,
        "f1_ai": 0.3333,
        "roc_auc": None,
        "tn": 20, "fp": 0, "fn": 16, "tp": 4,
    },
    MODEL_NAMES[2]: {
        "accuracy": 0.525,
        "precision_ai": 0.5714,
        "recall_ai": 0.20,
        "f1_ai": 0.2963,
        "roc_auc": 0.590,
        "tn": 17, "fp": 3, "fn": 16, "tp": 4,
    },
    MODEL_NAMES[3]: {
        "accuracy": 0.675,
        "precision_ai": 0.6842,
        "recall_ai": 0.65,
        "f1_ai": 0.6667,
        "roc_auc": 0.745,
        "tn": 14, "fp": 6, "fn": 7, "tp": 13,
    },
}

# Model 1 is excluded from valid model selection because its checkpoint
# did not load all expected attention-bias parameters.
INVALID_FOR_SELECTION = {
    MODEL_NAMES[0]: (
        "Checkpoint incompatibility: 36 missing attention-bias tensors "
        "and 24 unexpected checkpoint tensors."
    )
}


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    if value in ("", None):
        return None
    return float(value)


def fmt(value, digits=4):
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def load_data():
    metrics_rows = read_csv(METRICS_FILE)
    error_rows = read_csv(ERRORS_FILE)
    video_rows = read_csv(VIDEOS_FILE)

    metrics = {
        row["method"]: row
        for row in metrics_rows
        if row["method"] in MODEL_NAMES
    }

    missing = set(MODEL_NAMES) - set(metrics)
    if missing:
        raise ValueError(f"Missing model metrics: {sorted(missing)}")

    if len(video_rows) != 39:
        print(
            f"[WARNING] Expected 39 independent videos; "
            f"found {len(video_rows)}."
        )

    return metrics, error_rows, video_rows


def task_2_error_analysis(error_rows, video_rows):
    errors_by_model = Counter()
    error_types_by_model = defaultdict(Counter)
    difficult_videos = defaultdict(list)

    for row in error_rows:
        model = row["model"]
        video_id = row["video_id"]
        error_type = row["error_type"]

        errors_by_model[model] += 1
        error_types_by_model[model][error_type] += 1
        difficult_videos[video_id].append(
            f"{model}: {error_type}"
        )

    error_summary = []

    for model in MODEL_NAMES:
        fp = error_types_by_model[model]["FALSE_POSITIVE"]
        fn = error_types_by_model[model]["FALSE_NEGATIVE"]

        error_summary.append({
            "model": model,
            "total_errors": errors_by_model[model],
            "false_positives": fp,
            "false_negatives": fn,
            "checkpoint_validity": (
                "INVALID_FOR_SELECTION"
                if model in INVALID_FOR_SELECTION
                else "No loading incompatibility identified"
            ),
        })

    write_csv(OUTPUT_DIR / "independent_error_summary.csv", error_summary)

    hard_videos = []

    for row in video_rows:
        video_id = row["video_id"]
        incorrect = int(row["models_incorrect"])

        hard_videos.append({
            "video_id": video_id,
            "true_label": row["true_label"],
            "models_correct": row["models_correct"],
            "models_incorrect": row["models_incorrect"],
            "agreement_type": row["agreement_type"],
            "error_details": " | ".join(difficult_videos[video_id]),
        })

    hard_videos.sort(
        key=lambda x: (
            -int(x["models_incorrect"]),
            x["video_id"],
        )
    )

    write_csv(
        OUTPUT_DIR / "independent_difficult_videos.csv",
        hard_videos,
    )

    unanimous_wrong = [
        row for row in video_rows
        if int(row["models_incorrect"]) == 4
    ]

    unanimous_correct = [
        row for row in video_rows
        if int(row["models_correct"]) == 4
    ]

    summary = {
        "videos_analyzed": len(video_rows),
        "total_model_errors": len(error_rows),
        "errors_by_model": dict(errors_by_model),
        "unanimously_wrong_videos": [
            row["video_id"] for row in unanimous_wrong
        ],
        "unanimously_correct_videos": [
            row["video_id"] for row in unanimous_correct
        ],
        "videos_with_errors_by_number_of_models": {
            str(count): sum(
                int(row["models_incorrect"]) == count
                for row in video_rows
            )
            for count in range(5)
        },
    }

    with (OUTPUT_DIR / "independent_error_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2)

    return summary, error_summary, hard_videos


def task_3_original_vs_independent(metrics):
    comparison = []

    for model in MODEL_NAMES:
        original = ORIGINAL_METRICS[model]
        independent = metrics[model]

        row = {
            "model": model,
            "original_samples": 40,
            "independent_samples": int(float(independent["samples"])),
            "original_accuracy": original["accuracy"],
            "independent_accuracy": number(independent["accuracy"]),
            "accuracy_change": (
                number(independent["accuracy"]) - original["accuracy"]
            ),
            "original_precision_ai": original["precision_ai"],
            "independent_precision_ai": number(
                independent["precision_ai"]
            ),
            "original_recall_ai": original["recall_ai"],
            "independent_recall_ai": number(
                independent["recall_ai"]
            ),
            "original_f1_ai": original["f1_ai"],
            "independent_f1_ai": number(independent["f1_ai"]),
            "original_roc_auc": original["roc_auc"],
            "independent_roc_auc": number(independent["roc_auc"]),
            "selection_status": (
                "EXCLUDED - CHECKPOINT INCOMPATIBILITY"
                if model in INVALID_FOR_SELECTION
                else "ELIGIBLE FOR COMPARATIVE REVIEW"
            ),
        }

        comparison.append(row)

    write_csv(
        OUTPUT_DIR / "original_vs_independent_comparison.csv",
        comparison,
    )

    return comparison


def task_4_suitability(metrics):
    suitability = [
        {
            "model": MODEL_NAMES[0],
            "detection_quality": "Not reliable for selection",
            "independent_accuracy": number(metrics[MODEL_NAMES[0]]["accuracy"]),
            "independent_recall_ai": number(
                metrics[MODEL_NAMES[0]]["recall_ai"]
            ),
            "inference_time": "Not measured separately",
            "memory_usage": "Not measured",
            "implementation_complexity": "Medium",
            "decision": "Exclude until checkpoint compatibility is fixed",
        },
        {
            "model": MODEL_NAMES[1],
            "detection_quality": "Very poor AI recall",
            "independent_accuracy": number(metrics[MODEL_NAMES[1]]["accuracy"]),
            "independent_recall_ai": number(
                metrics[MODEL_NAMES[1]]["recall_ai"]
            ),
            "inference_time": "Not measured separately",
            "memory_usage": "Not measured",
            "implementation_complexity": "Low to medium",
            "decision": "Do not retain as a detector",
        },
        {
            "model": MODEL_NAMES[2],
            "detection_quality": "Best valid independent result",
            "independent_accuracy": number(metrics[MODEL_NAMES[2]]["accuracy"]),
            "independent_recall_ai": number(
                metrics[MODEL_NAMES[2]]["recall_ai"]
            ),
            "inference_time": "Not measured separately",
            "memory_usage": "Not measured",
            "implementation_complexity": "Medium",
            "decision": "Retain as primary candidate",
        },
        {
            "model": MODEL_NAMES[3],
            "detection_quality": "Weak independent generalization",
            "independent_accuracy": number(metrics[MODEL_NAMES[3]]["accuracy"]),
            "independent_recall_ai": number(
                metrics[MODEL_NAMES[3]]["recall_ai"]
            ),
            "inference_time": "Not measured separately",
            "memory_usage": "Not measured",
            "implementation_complexity": "High",
            "decision": "Do not retain as a production secondary model",
        },
    ]

    write_csv(
        OUTPUT_DIR / "model_suitability.csv",
        suitability,
    )

    return suitability


def build_report(
    metrics,
    error_summary,
    hard_videos,
    comparison,
    suitability,
    error_details,
):
    lines = [
        "# Final Video Detector Model Selection Report",
        "",
        "## 1. Evaluation scope",
        "",
        "- Original evaluation: 40 videos (20 AI, 20 HUMAN).",
        "- Independent evaluation: 39 unique videos (19 AI, 20 HUMAN).",
        "- One byte-identical duplicate was excluded from the independent set.",
        "- Existing thresholds were retained; no threshold tuning was performed.",
        "- Independent inference completed for all four models.",
        "- Total reported CPU inference time across all four models: 13 minutes 59 seconds.",
        "- Per-model inference time and peak memory were not separately measured.",
        "",
        "The independent set is only fully independent if its videos were not "
        "used in training, checkpoint selection, or earlier development.",
        "",
        "## 2. Independent validation results",
        "",
        "| Model | Accuracy | Balanced accuracy | AI precision | AI recall | F1 | MCC | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for model in MODEL_NAMES:
        row = metrics[model]
        lines.append(
            f"| {model} "
            f"| {fmt(number(row['accuracy']))} "
            f"| {fmt(number(row['balanced_accuracy']))} "
            f"| {fmt(number(row['precision_ai']))} "
            f"| {fmt(number(row['recall_ai']))} "
            f"| {fmt(number(row['f1_ai']))} "
            f"| {fmt(number(row['mcc']))} "
            f"| {fmt(number(row['roc_auc']))} |"
        )

    lines += [
        "",
        "### Interpretation",
        "",
        "- Model 3 achieved the strongest valid independent results: "
        "64.10% accuracy, 63.82% balanced accuracy, and MCC 0.2839.",
        "- Model 2 achieved 100% AI precision but only 5.26% AI recall. "
        "It missed almost all AI videos and is unsuitable as a standalone detector.",
        "- Model 4 declined from 67.50% original accuracy to 48.72% "
        "independent accuracy. Its independent MCC was negative.",
        "- Model 1's metrics are not valid for final selection because "
        "its checkpoint did not load all expected attention-bias parameters.",
        "",
        "## 3. Independent error analysis",
        "",
        "| Model | Total errors | False positives | False negatives |",
        "|---|---:|---:|---:|",
    ]

    for row in error_summary:
        lines.append(
            f"| {row['model']} "
            f"| {row['total_errors']} "
            f"| {row['false_positives']} "
            f"| {row['false_negatives']} |"
        )

    lines += [
        "",
        f"- Videos analyzed: {error_details['videos_analyzed']}.",
        f"- Total model errors: {error_details['total_model_errors']}.",
        f"- Unanimously wrong videos: "
        f"{len(error_details['unanimously_wrong_videos'])}.",
        f"- Unanimously correct videos: "
        f"{len(error_details['unanimously_correct_videos'])}.",
        "",
        "The detailed per-video error list is in "
        "`independent_difficult_videos.csv`.",
        "",
        "## 4. Original versus independent performance",
        "",
        "| Model | Original accuracy | Independent accuracy | Change |",
        "|---|---:|---:|---:|",
    ]

    for row in comparison:
        lines.append(
            f"| {row['model']} "
            f"| {fmt(row['original_accuracy'])} "
            f"| {fmt(row['independent_accuracy'])} "
            f"| {fmt(row['accuracy_change'], 4)} |"
        )

    lines += [
        "",
        "The original and independent datasets are different in size and "
        "composition. Performance changes are descriptive and should not "
        "be interpreted as a controlled statistical comparison.",
        "",
        "## 5. Model suitability",
        "",
        "| Model | Detection assessment | Complexity | Decision |",
        "|---|---|---|---|",
    ]

    for row in suitability:
        lines.append(
            f"| {row['model']} "
            f"| {row['detection_quality']} "
            f"| {row['implementation_complexity']} "
            f"| {row['decision']} |"
        )

    lines += [
        "",
        "### Runtime and memory",
        "",
        "- The four-model independent run took 13 minutes 59 seconds on CPU.",
        "- Per-model latency was not recorded, so individual speed rankings "
        "cannot be established.",
        "- Peak RAM and VRAM were not recorded, so memory comparisons "
        "cannot be established.",
        "- Model 4 has the highest implementation complexity because it "
        "uses multiple visual and motion components.",
        "",
        "## 6. Final retention decision",
        "",
        "### Primary candidate: Model 3 - VideoMAE-K400 + V-PVP",
        "",
        "Retain Model 3 as the primary video-detection candidate. It has the "
        "best valid independent performance among the evaluated models. "
        "Its results are still moderate, not sufficient to claim production-grade "
        "reliability.",
        "",
        "### Secondary model: None",
        "",
        "Do not retain a secondary model at this stage:",
        "",
        "- Model 1 is excluded until its checkpoint-loading incompatibility "
        "is resolved and re-evaluated.",
        "- Model 2 has inadequate AI recall.",
        "- Model 4 has weak independent performance and adds substantial "
        "implementation complexity.",
        "",
        "### Required before production",
        "",
        "1. Verify Model 3 on a larger, provenance-checked independent dataset.",
        "2. Include diverse AI-generation methods, resolutions, compression "
        "levels, durations, and real-camera footage.",
        "3. Measure per-video latency and peak memory on the intended deployment hardware.",
        "4. Evaluate false-positive and false-negative costs against the "
        "actual application requirements.",
        "5. Do not describe the detector as definitive proof that a video is "
        "AI-generated. Treat predictions as probabilistic evidence.",
        "",
        "## 7. Important limitations",
        "",
        "- The independent set contains only 39 videos.",
        "- A byte-level duplicate audit does not detect re-encoded, cropped, "
        "or otherwise transformed duplicates.",
        "- Dataset provenance and training-set overlap must be verified.",
        "- Model 1's independent results are compromised by checkpoint loading.",
        "- Model scores from different models are not assumed to be calibrated "
        "or directly comparable.",
        "- No ensemble is recommended: exploratory voting did not outperform "
        "the best valid standalone candidate.",
        "",
        "## 8. Decision summary",
        "",
        "**Retain Model 3 as the primary candidate. Do not retain a secondary "
        "model for now. Keep Model 1 excluded pending a verified checkpoint "
        "compatibility fix.**",
        "",
    ]

    report_path = OUTPUT_DIR / "FINAL_MODEL_DECISION.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    return report_path


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("FINAL VIDEO DETECTOR ANALYSIS - TASKS 2 TO 5")
    print("=" * 72)

    metrics, errors, videos = load_data()

    print(f"Independent metrics loaded: {len(metrics)} models")
    print(f"Independent error records: {len(errors)}")
    print(f"Per-video records: {len(videos)}")

    error_details, error_summary, hard_videos = task_2_error_analysis(
        errors, videos
    )
    comparison = task_3_original_vs_independent(metrics)
    suitability = task_4_suitability(metrics)

    report_path = build_report(
        metrics,
        error_summary,
        hard_videos,
        comparison,
        suitability,
        error_details,
    )

    print("\nGenerated files:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        if path.is_file():
            print(f"  {path.relative_to(ROOT)}")

    print("\nFINAL PROVISIONAL DECISION")
    print("Primary candidate: Model 3 - VideoMAE-K400 + V-PVP")
    print("Secondary model: None")
    print("Model 1: Excluded pending checkpoint compatibility resolution")

    print(f"\nFinal report: {report_path.relative_to(ROOT)}")
    print("\n[PASS] Final model analysis generated.")


if __name__ == "__main__":
    main()