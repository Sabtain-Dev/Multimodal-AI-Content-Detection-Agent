
from pathlib import Path

import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "model_comparison"
    / "normalized_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "model_comparison"
    / "phase4_score_audit"
)

# Explicitly list models whose ai_score has been verified
# to represent a probability between 0 and 1.
#
# Do not add a model merely because its scores fall in this range.
PROBABILITY_MODELS = {
    "Model 3 - VideoMAE-K400 + V-PVP",
    "Model 4 - AEGIS",
}

# Number of bins used for Expected Calibration Error.
ECE_BINS = 10


def load_predictions():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required = {
        "model",
        "video_id",
        "true_label",
        "predicted_label",
        "ai_score",
        "status",
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing columns: {required - set(df.columns)}"
        )

    df = df[df["status"] == "SUCCESS"].copy()

    df["ai_score"] = pd.to_numeric(
        df["ai_score"],
        errors="coerce",
    )

    return df


def calculate_ece(y_true, probabilities):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    bin_edges = np.linspace(0, 1, ECE_BINS + 1)

    ece = 0.0

    for index in range(ECE_BINS):
        lower = bin_edges[index]
        upper = bin_edges[index + 1]

        if index == ECE_BINS - 1:
            mask = (
                (probabilities >= lower)
                & (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower)
                & (probabilities < upper)
            )

        if not mask.any():
            continue

        confidence = probabilities[mask].mean()
        accuracy = y_true[mask].mean()

        ece += (
            mask.mean()
            * abs(confidence - accuracy)
        )

    return float(ece)


def audit_model(model_name, group):
    scores = group["ai_score"]

    valid = group.dropna(
        subset=["ai_score"]
    ).copy()

    result = {
        "model": model_name,
        "total_predictions": int(len(group)),
        "available_scores": int(len(valid)),
        "missing_scores": int(scores.isna().sum()),
        "score_coverage": float(scores.notna().mean()),
        "minimum": None,
        "maximum": None,
        "mean": None,
        "std": None,
        "ai_mean": None,
        "human_mean": None,
        "roc_auc": None,
        "brier_score": None,
        "ece": None,
        "probability_status": (
            model_name in PROBABILITY_MODELS
        ),
    }

    if valid.empty:
        return result, None

    result.update({
        "minimum": float(valid["ai_score"].min()),
        "maximum": float(valid["ai_score"].max()),
        "mean": float(valid["ai_score"].mean()),
        "std": float(valid["ai_score"].std()),
    })

    result["ai_mean"] = float(
        valid.loc[
            valid["true_label"] == "AI",
            "ai_score",
        ].mean()
    )

    result["human_mean"] = float(
        valid.loc[
            valid["true_label"] == "HUMAN",
            "ai_score",
        ].mean()
    )

    # ROC-AUC can be computed on complete valid score rows
    # if larger scores indicate stronger AI evidence.
    y_true = (
        valid["true_label"] == "AI"
    ).astype(int)

    if y_true.nunique() == 2:
        result["roc_auc"] = float(
            roc_auc_score(
                y_true,
                valid["ai_score"],
            )
        )

    # Probability calibration metrics are only valid
    # for verified AI probabilities in [0, 1].
    is_probability_model = (
        model_name in PROBABILITY_MODELS
    )

    complete = (
        len(valid) == len(group)
        and len(valid) > 0
    )

    in_probability_range = (
        valid["ai_score"].between(0, 1).all()
    )

    if (
        is_probability_model
        and complete
        and in_probability_range
        and y_true.nunique() == 2
    ):
        probabilities = valid["ai_score"].to_numpy()

        result["brier_score"] = float(
            brier_score_loss(
                y_true,
                probabilities,
            )
        )

        result["ece"] = calculate_ece(
            y_true.to_numpy(),
            probabilities,
        )

    return result, valid


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PHASE 4 - TASK 5.2: PREDICTION SCORE AUDIT")
    print("=" * 72)

    df = load_predictions()

    results = []
    distribution_rows = []

    for model_name, group in df.groupby("model"):
        print(f"\nAuditing: {model_name}")

        result, valid = audit_model(
            model_name,
            group,
        )

        results.append(result)

        print(
            f"  Score coverage: "
            f"{result['available_scores']}/"
            f"{result['total_predictions']}"
        )

        if valid is not None:
            for label, label_group in valid.groupby(
                "true_label"
            ):
                distribution_rows.append({
                    "model": model_name,
                    "true_label": label,
                    "count": len(label_group),
                    "mean_score": float(
                        label_group["ai_score"].mean()
                    ),
                    "median_score": float(
                        label_group["ai_score"].median()
                    ),
                    "std_score": float(
                        label_group["ai_score"].std()
                    ),
                    "minimum": float(
                        label_group["ai_score"].min()
                    ),
                    "maximum": float(
                        label_group["ai_score"].max()
                    ),
                })

    summary = pd.DataFrame(results)

    distributions = pd.DataFrame(
        distribution_rows
    )

    summary.to_csv(
        OUTPUT_DIR / "score_audit_summary.csv",
        index=False,
    )

    distributions.to_csv(
        OUTPUT_DIR / "score_distributions.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "score_audit_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\nSCORE AUDIT SUMMARY")

    print(
        summary[
            [
                "model",
                "available_scores",
                "missing_scores",
                "roc_auc",
                "brier_score",
                "ece",
            ]
        ].to_string(index=False)
    )

    print("\nGenerated files:")
    print("  score_audit_summary.csv")
    print("  score_distributions.csv")
    print("  score_audit_summary.json")

    print("\n[PASS] Prediction score audit completed.")


if __name__ == "__main__":
    main()