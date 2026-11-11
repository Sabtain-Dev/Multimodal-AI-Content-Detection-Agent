
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "validation"
)

INPUT_FILE = (
    RESULTS_DIR
    / "validation_predictions.csv"
)

VALIDATION_MANIFEST = (
    RESULTS_DIR
    / "validation_manifest.csv"
)

NORMALIZED_PREDICTIONS = (
    PROJECT_ROOT
    / "results"
    / "model_comparison"
    / "normalized_predictions.csv"
)

OUTPUT_DIR = (
    RESULTS_DIR
    / "ensemble_analysis"
)

MODEL_NAMES = [
    "Model 1 - VideoMAE",
    "Model 2 - CommunityForensics",
    "Model 3 - VideoMAE-K400 + V-PVP",
    "Model 4 - AEGIS",
]

# Only use models with verified AI probability scores.
PROBABILITY_MODELS = {
    "Model 3 - VideoMAE-K400 + V-PVP",
    "Model 4 - AEGIS",
}


def create_validation_predictions():
    if not VALIDATION_MANIFEST.is_file():
        raise FileNotFoundError(
            f"Missing validation manifest: {VALIDATION_MANIFEST}. "
            "Run prepare_validation.py first."
        )

    if not NORMALIZED_PREDICTIONS.is_file():
        raise FileNotFoundError(
            f"Missing normalized model predictions: "
            f"{NORMALIZED_PREDICTIONS}. "
            "Run normalize_predictions.py first."
        )

    manifest = pd.read_csv(VALIDATION_MANIFEST)
    required_manifest = {"video_id", "true_label"}
    if not required_manifest.issubset(manifest.columns):
        raise ValueError(
            "Validation manifest is missing columns: "
            f"{required_manifest - set(manifest.columns)}"
        )

    manifest = manifest[["video_id", "true_label"]].copy()
    manifest["video_id"] = manifest["video_id"].astype(str)
    manifest["true_label"] = (
        manifest["true_label"].astype(str).str.upper()
    )

    if manifest.empty:
        raise ValueError("Validation manifest contains no videos.")

    if manifest["video_id"].duplicated().any():
        raise ValueError(
            "Validation manifest contains duplicate video IDs."
        )

    predictions = pd.read_csv(NORMALIZED_PREDICTIONS)
    required_predictions = {
        "model",
        "video_id",
        "true_label",
        "predicted_label",
        "ai_score",
        "status",
    }
    if not required_predictions.issubset(predictions.columns):
        raise ValueError(
            "Normalized predictions are missing columns: "
            f"{required_predictions - set(predictions.columns)}"
        )

    predictions["video_id"] = predictions["video_id"].astype(str)
    predictions = predictions[
        predictions["video_id"].isin(manifest["video_id"])
    ].copy()

    checked = predictions.merge(
        manifest,
        on="video_id",
        how="left",
        suffixes=("_prediction", "_manifest"),
        validate="many_to_one",
    )
    prediction_labels = (
        checked["true_label_prediction"].astype(str).str.upper()
    )
    if not prediction_labels.equals(checked["true_label_manifest"]):
        raise ValueError(
            "Normalized prediction labels disagree with the "
            "validation manifest."
        )

    manifest_labels = manifest.set_index("video_id")["true_label"]
    predictions["true_label"] = predictions["video_id"].map(
        manifest_labels
    )

    video_ids = validate_complete_predictions(predictions)
    if set(video_ids) != set(manifest["video_id"]):
        raise ValueError(
            "Normalized predictions do not cover exactly the videos "
            "listed in the validation manifest."
        )

    predictions.to_csv(INPUT_FILE, index=False)
    print(
        "Created validation predictions by filtering the existing "
        "normalized evaluation results. These are reused predictions, "
        "not independent validation results."
    )


def load_predictions():
    if not INPUT_FILE.exists():
        create_validation_predictions()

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

    df["true_label"] = (
        df["true_label"].astype(str).str.upper()
    )

    df["predicted_label"] = (
        df["predicted_label"].astype(str).str.upper()
    )

    df["ai_score"] = pd.to_numeric(
        df["ai_score"],
        errors="coerce",
    )

    if not set(df["true_label"]).issubset(
        {"AI", "HUMAN"}
    ):
        raise ValueError("Invalid ground-truth labels.")

    if not set(df["predicted_label"]).issubset(
        {"AI", "HUMAN"}
    ):
        raise ValueError("Invalid predicted labels.")

    if df.duplicated(
        subset=["model", "video_id"]
    ).any():
        raise ValueError(
            "Duplicate model/video prediction records found."
        )

    return df


def validate_complete_predictions(df):
    models = set(df["model"])

    missing_models = set(MODEL_NAMES) - models

    if missing_models:
        raise ValueError(
            f"Missing model predictions: {missing_models}"
        )

    expected_ids = set(
        df.loc[
            df["model"] == MODEL_NAMES[0],
            "video_id",
        ]
    )

    if not expected_ids:
        raise ValueError("No validation videos found.")

    for model in MODEL_NAMES:
        group = df[df["model"] == model]

        actual_ids = set(group["video_id"])

        if actual_ids != expected_ids:
            raise ValueError(
                f"{model} does not cover the same "
                "validation videos."
            )

        labels = group.set_index(
            "video_id"
        )["true_label"]

        reference = df[
            df["model"] == MODEL_NAMES[0]
        ].set_index("video_id")["true_label"]

        if not labels.sort_index().equals(
            reference.sort_index()
        ):
            raise ValueError(
                f"Ground-truth labels disagree for {model}."
            )

    if len(expected_ids) < 2:
        raise ValueError(
            "At least two validation videos are required."
        )

    return sorted(expected_ids)


def calculate_metrics(y_true, y_pred, y_score=None):
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    result = {
        "samples": int(len(y_true)),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "roc_auc": None,
    }

    if (
        y_score is not None
        and len(np.unique(y_true)) == 2
    ):
        result["roc_auc"] = float(
            roc_auc_score(
                y_true,
                y_score,
            )
        )

    return result


def evaluate_hard_voting(predictions):
    pivot = predictions.pivot(
        index="video_id",
        columns="model",
        values="predicted_label",
    )

    ai_votes = (
        pivot[MODEL_NAMES] == "AI"
    ).sum(axis=1)

    human_votes = (
        pivot[MODEL_NAMES] == "HUMAN"
    ).sum(axis=1)

    labels = predictions.drop_duplicates(
        "video_id"
    ).set_index("video_id")["true_label"]

    output = pd.DataFrame({
        "video_id": pivot.index,
        "ai_votes": ai_votes.values,
        "human_votes": human_votes.values,
        "true_label": labels.loc[pivot.index].values,
    })

    output["predicted_label"] = np.where(
        output["ai_votes"] > output["human_votes"],
        "AI",
        np.where(
            output["human_votes"] > output["ai_votes"],
            "HUMAN",
            "ABSTAIN",
        ),
    )

    output.to_csv(
        OUTPUT_DIR / "hard_voting_predictions.csv",
        index=False,
    )

    decided = output[
        output["predicted_label"] != "ABSTAIN"
    ]

    y_true = (
        decided["true_label"] == "AI"
    ).astype(int)

    y_pred = (
        decided["predicted_label"] == "AI"
    ).astype(int)

    metrics = {
        "method": "HARD_VOTING",
        "total_samples": int(len(output)),
        "decided_samples": int(len(decided)),
        "abstained_samples": int(
            (output["predicted_label"] == "ABSTAIN").sum()
        ),
        "coverage": float(
            len(decided) / len(output)
        ),
        "metrics_on_decided_samples": None,
    }

    if len(decided):
        metrics["metrics_on_decided_samples"] = (
            calculate_metrics(y_true, y_pred)
        )

    return metrics


def evaluate_soft_voting(predictions):
    score_groups = []

    for model in PROBABILITY_MODELS:
        group = predictions[
            predictions["model"] == model
        ].copy()

        if group["ai_score"].isna().any():
            print(
                f"[SKIP] {model}: incomplete AI scores."
            )
            return None

        if not group["ai_score"].between(0, 1).all():
            print(
                f"[SKIP] {model}: scores outside [0, 1]."
            )
            return None

        scores = group.set_index(
            "video_id"
        )["ai_score"]

        score_groups.append(scores.rename(model))

    if len(score_groups) < 2:
        print(
            "[SKIP] Soft voting requires at least "
            "two verified probability models."
        )
        return None

    score_df = pd.concat(
        score_groups,
        axis=1,
        join="inner",
    )

    if score_df.isna().any().any():
        raise ValueError(
            "Soft voting score alignment failed."
        )

    average_scores = score_df.mean(axis=1)

    # Fixed 0.5 decision threshold.
    # Do not optimize this threshold on validation data.
    predicted = (
        average_scores >= 0.5
    ).astype(int)

    truth = predictions.drop_duplicates(
        "video_id"
    ).set_index("video_id")

    y_true = (
        truth.loc[average_scores.index, "true_label"]
        == "AI"
    ).astype(int)

    metrics = calculate_metrics(
        y_true,
        predicted,
        average_scores,
    )

    output = pd.DataFrame({
        "video_id": average_scores.index,
        "true_label": np.where(
            y_true == 1,
            "AI",
            "HUMAN",
        ),
        "ai_score": average_scores.values,
        "predicted_label": np.where(
            predicted == 1,
            "AI",
            "HUMAN",
        ),
    })

    output.to_csv(
        OUTPUT_DIR / "soft_voting_predictions.csv",
        index=False,
    )

    return {
        "method": "SOFT_VOTING",
        "models": list(PROBABILITY_MODELS),
        "threshold": 0.5,
        **metrics,
    }


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 72)
    print("PHASE 4 - TASK 5.4: ENSEMBLE FEASIBILITY")
    print("=" * 72)

    predictions = load_predictions()

    video_ids = validate_complete_predictions(
        predictions
    )

    print(f"Validation videos: {len(video_ids)}")

    results = []

    # Evaluate individual models first.
    for model in MODEL_NAMES:
        group = predictions[
            predictions["model"] == model
        ].sort_values("video_id")

        y_true = (
            group["true_label"] == "AI"
        ).astype(int)

        y_pred = (
            group["predicted_label"] == "AI"
        ).astype(int)

        scores = None

        if model in PROBABILITY_MODELS:
            if (
                group["ai_score"].notna().all()
                and group["ai_score"].between(0, 1).all()
            ):
                scores = group["ai_score"].to_numpy()

        metrics = calculate_metrics(
            y_true,
            y_pred,
            scores,
        )

        results.append({
            "method": model,
            **metrics,
        })

    hard = evaluate_hard_voting(
        predictions
    )

    results.append(hard)

    soft = evaluate_soft_voting(
        predictions
    )

    if soft is not None:
        results.append(soft)

    with open(
        OUTPUT_DIR / "ensemble_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False,
        )

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT_DIR / "ensemble_metrics.csv",
        index=False,
    )

    print("\nENSEMBLE COMPARISON")

    print(
        summary[
            [
                "method",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
            ]
        ].to_string(index=False)
    )

    print("\nGenerated files:")
    print("  ensemble_metrics.json")
    print("  ensemble_metrics.csv")
    print("  hard_voting_predictions.csv")

    if soft is not None:
        print("  soft_voting_predictions.csv")

    print(
        "\n[PASS] Ensemble feasibility evaluation completed."
    )


if __name__ == "__main__":
    main()