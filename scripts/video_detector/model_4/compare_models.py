import csv
import json
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_CSV = (
    PROJECT_ROOT / "results" / "model_comparison"
    / "normalized_predictions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "model_comparison"

MODELS = [
    "Model 1 - VideoMAE",
    "Model 2 - CommunityForensics",
    "Model 3 - VideoMAE-K400 + V-PVP",
    "Model 4 - AEGIS",
]

LABEL_TO_INT = {"HUMAN": 0, "AI": 1}


def load_predictions():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Normalized predictions not found: {INPUT_CSV}"
        )

    predictions = {model: {} for model in MODELS}

    with INPUT_CSV.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            model = row["model"]
            video_id = row["video_id"]

            if model not in predictions:
                raise ValueError(f"Unexpected model: {model}")

            if video_id in predictions[model]:
                raise ValueError(
                    f"Duplicate prediction: {model} / {video_id}"
                )

            predictions[model][video_id] = row

    return predictions


def calculate_metrics(rows):
    y_true = [
        LABEL_TO_INT[row["true_label"]]
        for row in rows
    ]

    y_pred = [
        LABEL_TO_INT[row["predicted_label"]]
        for row in rows
    ]

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    scores = [
        float(row["ai_score"])
        if row["ai_score"] not in ("", None)
        else None
        for row in rows
    ]

    # ROC-AUC is only valid when every common sample has an AI score.
    if (
        all(score is not None for score in scores)
        and len(set(y_true)) == 2
    ):
        auc = roc_auc_score(y_true, scores)
    else:
        auc = None

    return {
        "samples": len(rows),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    print("=" * 72)
    print("PHASE 3 - TASK 4.2: UNIFIED MODEL COMPARISON")
    print("=" * 72)

    predictions = load_predictions()

    for model in MODELS:
        print(
            f"{model}: "
            f"{len(predictions[model])} successful predictions"
        )

    # Use only videos with successful predictions from every model.
    common_ids = set.intersection(
        *(set(predictions[model]) for model in MODELS)
    )

    if not common_ids:
        raise RuntimeError("No common videos found across all four models.")

    print(f"\nCommon comparison samples: {len(common_ids)} / 40")

    if len(common_ids) < 40:
        print(
            "[WARNING] Comparison uses fewer than 40 videos. "
            "Check model coverage before interpreting results."
        )

    metrics_report = {}
    comparison_rows = []

    for model in MODELS:
        rows = [
            predictions[model][video_id]
            for video_id in sorted(common_ids)
        ]

        metrics = calculate_metrics(rows)
        metrics_report[model] = metrics

        comparison_rows.append({
            "model": model,
            **metrics,
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with (OUTPUT_DIR / "model_comparison_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump({
            "comparison_samples": len(common_ids),
            "threshold_policy": "Original stored predictions; no retuning",
            "models": metrics_report,
        }, file, indent=2)

    with (OUTPUT_DIR / "model_comparison_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        fieldnames = list(comparison_rows[0].keys())
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(comparison_rows)

    with (OUTPUT_DIR / "confusion_matrices.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "model", "actual_human_predicted_human",
            "actual_human_predicted_ai",
            "actual_ai_predicted_human",
            "actual_ai_predicted_ai",
        ])

        for model, metrics in metrics_report.items():
            writer.writerow([
                model,
                metrics["tn"],
                metrics["fp"],
                metrics["fn"],
                metrics["tp"],
            ])

    print("\n" + "=" * 72)
    print("COMPARATIVE RESULTS")
    print("=" * 72)

    print(
        f"{'Model':<39} {'Accuracy':>9} {'Precision':>10} "
        f"{'Recall':>9} {'F1':>9} {'AUC':>9}"
    )

    for model, metrics in metrics_report.items():
        auc = (
            f"{metrics['roc_auc']:.4f}"
            if metrics["roc_auc"] is not None
            else "N/A"
        )

        print(
            f"{model:<39} "
            f"{metrics['accuracy']:>9.4f} "
            f"{metrics['precision']:>10.4f} "
            f"{metrics['recall']:>9.4f} "
            f"{metrics['f1']:>9.4f} "
            f"{auc:>9}"
        )

    print("\nConfusion matrices:")
    for model, metrics in metrics_report.items():
        print(f"\n{model}")
        print(
            f"TN={metrics['tn']}  FP={metrics['fp']}  "
            f"FN={metrics['fn']}  TP={metrics['tp']}"
        )

    print("\nSaved:")
    print("  results/model_comparison/model_comparison_metrics.json")
    print("  results/model_comparison/model_comparison_metrics.csv")
    print("  results/model_comparison/confusion_matrices.csv")

    print("\n[PASS] Unified comparison completed.")


if __name__ == "__main__":
    main()