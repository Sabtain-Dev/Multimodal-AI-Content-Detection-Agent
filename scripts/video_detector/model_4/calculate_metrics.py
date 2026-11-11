
"""Calculate AEGIS metrics and perform error analysis."""

import csv
import json
from pathlib import Path

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from scripts.video_detector.model_4.inference_utils import (
    PROJECT_ROOT,
    PROBABILITY_KEYS,
    THRESHOLD,
)


INPUT_CSV = PROJECT_ROOT / "results" / "model4_evaluation.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "model4_analysis"

CONFUSION_PATH = OUTPUT_DIR / "confusion_matrix.csv"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
ROC_PATH = OUTPUT_DIR / "roc_curve.csv"
ERRORS_PATH = OUTPUT_DIR / "classification_errors.csv"


SCORE_NAMES = {
    "ai_probability": "Main AEGIS",
    "pixel_prob": "Pixel",
    "motion_prob": "Motion",
    "consistency_prob": "Consistency",
    "pixel_motion_prob": "Pixel + Motion",
    "pixel_consistency_prob": "Pixel + Consistency",
    "motion_consistency_prob": "Motion + Consistency",
}


def load_evaluation_data():
    """Load and validate the batch evaluation CSV."""

    if not INPUT_CSV.is_file():
        raise FileNotFoundError(
            f"Evaluation CSV not found: {INPUT_CSV}"
        )

    with INPUT_CSV.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise RuntimeError("Evaluation CSV contains no records.")

    required_columns = {
        "video_path",
        "true_label",
        *PROBABILITY_KEYS,
    }

    missing = required_columns - set(rows[0].keys())

    if missing:
        raise KeyError(
            f"Evaluation CSV is missing columns: {sorted(missing)}"
        )

    return rows


def calculate_score_metrics(y_true, probabilities, threshold):
    """Calculate classification and ranking metrics."""

    y_pred = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = (
        float(tn / (tn + fp))
        if (tn + fp) > 0
        else 0.0
    )

    auc = (
        float(roc_auc_score(y_true, probabilities))
        if len(np.unique(y_true)) == 2
        else None
    )

    return {
        "threshold": float(threshold),
        "sample_count": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "specificity": specificity,
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "roc_auc": auc,
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        },
    }


def write_confusion_matrix(matrix):
    """Save the main AEGIS confusion matrix."""

    tn = matrix["TN"]
    fp = matrix["FP"]
    fn = matrix["FN"]
    tp = matrix["TP"]

    with CONFUSION_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(["Actual / Predicted", "HUMAN", "AI"])
        writer.writerow(["HUMAN", tn, fp])
        writer.writerow(["AI", fn, tp])


def write_roc_curve(y_true, probabilities):
    """Save ROC coordinates for the main AEGIS score."""

    if len(np.unique(y_true)) != 2:
        print("[WARNING] ROC curve requires both classes.")
        return

    fpr, tpr, thresholds = roc_curve(y_true, probabilities)

    with ROC_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(["false_positive_rate", "true_positive_rate", "threshold"])

        for x, y, threshold in zip(fpr, tpr, thresholds):
            writer.writerow([float(x), float(y), float(threshold)])


def write_classification_errors(rows):
    """Save false positives and false negatives for the main score."""

    errors = []

    for row in rows:
        true_label = int(row["true_label"])
        probability = float(row["ai_probability"])
        predicted_label = int(probability >= THRESHOLD)

        if true_label == 0 and predicted_label == 1:
            error_type = "FALSE_POSITIVE"

        elif true_label == 1 and predicted_label == 0:
            error_type = "FALSE_NEGATIVE"

        else:
            continue

        errors.append({
            "video_path": row["video_path"],
            "true_class": row.get("true_class", ""),
            "predicted_class": (
                "AI" if predicted_label == 1 else "HUMAN"
            ),
            "ai_probability": probability,
            "error_type": error_type,
        })

    with ERRORS_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        fieldnames = [
            "video_path",
            "true_class",
            "predicted_class",
            "ai_probability",
            "error_type",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(errors)

    return errors


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("AEGIS - METRICS AND ERROR ANALYSIS")
    print("=" * 70)

    print(f"Input: {INPUT_CSV}")
    print(f"Threshold: {THRESHOLD}")

    rows = load_evaluation_data()

    y_true = np.array(
        [int(row["true_label"]) for row in rows],
        dtype=int,
    )

    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError("Ground-truth labels must be 0 or 1.")

    if len(np.unique(y_true)) != 2:
        raise ValueError(
            "Both human and AI classes are required for ROC-AUC."
        )

    all_metrics = {}

    print(f"\nEvaluation samples: {len(rows)}")
    print(f"Human samples: {int(np.sum(y_true == 0))}")
    print(f"AI samples: {int(np.sum(y_true == 1))}")

    # -------------------------------------------------
    # Evaluate all seven prediction heads
    # -------------------------------------------------

    for key in PROBABILITY_KEYS:
        probabilities = np.array(
            [float(row[key]) for row in rows],
            dtype=float,
        )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"Non-finite values found in {key}."
            )

        if np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError(
                f"Probabilities outside [0, 1] in {key}."
            )

        metrics = calculate_score_metrics(
            y_true,
            probabilities,
            THRESHOLD,
        )

        all_metrics[key] = {
            "name": SCORE_NAMES[key],
            **metrics,
        }

    # -------------------------------------------------
    # Main model summary
    # -------------------------------------------------

    main_metrics = all_metrics["ai_probability"]

    print("\n" + "=" * 70)
    print("MAIN AEGIS PERFORMANCE")
    print("=" * 70)

    for key in (
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
        "roc_auc",
    ):
        print(f"{key:22s}: {main_metrics[key]}")

    print("\nConfusion matrix:")
    print("                 Predicted HUMAN   Predicted AI")
    print(
        f"Actual HUMAN    "
        f"{main_metrics['confusion_matrix']['TN']:15d}"
        f"{main_metrics['confusion_matrix']['FP']:15d}"
    )
    print(
        f"Actual AI       "
        f"{main_metrics['confusion_matrix']['FN']:15d}"
        f"{main_metrics['confusion_matrix']['TP']:15d}"
    )

    # -------------------------------------------------
    # Seven-head comparison
    # -------------------------------------------------

    print("\n" + "=" * 70)
    print("SEVEN-HEAD COMPARISON")
    print("=" * 70)

    print(
        f"{'Head':25s} {'Accuracy':>10s} {'Precision':>10s} "
        f"{'Recall':>10s} {'F1':>10s} {'ROC-AUC':>10s}"
    )

    for key, metrics in all_metrics.items():
        auc = metrics["roc_auc"]

        print(
            f"{metrics['name']:25s} "
            f"{metrics['accuracy']:10.4f} "
            f"{metrics['precision']:10.4f} "
            f"{metrics['recall']:10.4f} "
            f"{metrics['f1']:10.4f} "
            f"{auc if auc is not None else float('nan'):10.4f}"
        )

    # -------------------------------------------------
    # Error analysis
    # -------------------------------------------------

    errors = write_classification_errors(rows)

    false_positives = sum(
        error["error_type"] == "FALSE_POSITIVE"
        for error in errors
    )

    false_negatives = sum(
        error["error_type"] == "FALSE_NEGATIVE"
        for error in errors
    )

    write_confusion_matrix(main_metrics["confusion_matrix"])

    main_probabilities = np.array(
        [float(row["ai_probability"]) for row in rows],
        dtype=float,
    )

    write_roc_curve(y_true, main_probabilities)

    # -------------------------------------------------
    # Save complete metrics
    # -------------------------------------------------

    report = {
        "model": "AEGIS",
        "checkpoint": "checkpoint_best.pt",
        "threshold": THRESHOLD,
        "label_mapping": {
            "HUMAN": 0,
            "AI": 1,
        },
        "sample_count": len(rows),
        "main_model": main_metrics,
        "seven_head_comparison": all_metrics,
        "error_analysis": {
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "total_errors": len(errors),
        },
        "interpretation_note": (
            "These are preliminary metrics on the supplied 40-video "
            "evaluation dataset. They are not an independent "
            "generalization estimate."
        ),
    }

    with METRICS_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("ERROR ANALYSIS")
    print("=" * 70)
    print(f"False positives: {false_positives}")
    print(f"False negatives: {false_negatives}")
    print(f"Total errors: {len(errors)}")

    print("\nSaved reports:")
    print(f"  Metrics: {METRICS_PATH}")
    print(f"  Confusion matrix: {CONFUSION_PATH}")
    print(f"  ROC coordinates: {ROC_PATH}")
    print(f"  Classification errors: {ERRORS_PATH}")

    print("\n[PASS] Metrics and error analysis completed.")


if __name__ == "__main__":
    main()