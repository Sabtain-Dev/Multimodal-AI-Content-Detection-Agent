
"""Evaluate fresh independent validation predictions and ensembles."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results" / "validation"
INPUT_FILE = RESULTS_DIR / "validation_predictions.csv"
MANIFEST_FILE = RESULTS_DIR / "validation_manifest.csv"

OUTPUT_DIR = RESULTS_DIR / "independent_evaluation"

MODELS = [
    "Model 1 - VideoMAE",
    "Model 2 - CommunityForensics",
    "Model 3 - VideoMAE-K400 + V-PVP",
    "Model 4 - AEGIS",
]

PROBABILITY_MODELS = [
    "Model 3 - VideoMAE-K400 + V-PVP",
    "Model 4 - AEGIS",
]


def calculate_ece(y_true, scores, bins=10):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)

    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0

    for index in range(bins):
        if index == bins - 1:
            mask = (
                (scores >= edges[index])
                & (scores <= edges[index + 1])
            )
        else:
            mask = (
                (scores >= edges[index])
                & (scores < edges[index + 1])
            )

        if not mask.any():
            continue

        confidence = scores[mask].mean()
        accuracy = y_true[mask].mean()

        ece += (
            mask.mean()
            * abs(accuracy - confidence)
        )

    return float(ece)


def calculate_metrics(group, include_probability):
    y_true = (
        group["true_label"].to_numpy() == "AI"
    ).astype(int)

    y_pred = (
        group["predicted_label"].to_numpy() == "AI"
    ).astype(int)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    result = {
        "samples": int(len(group)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision_ai": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall_ai": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "specificity_human": (
            float(tn / (tn + fp))
            if (tn + fp) else None
        ),
        "f1_ai": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "mcc": float(
            matthews_corrcoef(y_true, y_pred)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "roc_auc": None,
        "brier_score": None,
        "ece_10_bins": None,
    }

    if include_probability:
        scores = pd.to_numeric(
            group["ai_score"],
            errors="coerce",
        ).to_numpy(dtype=float)

        if (
            len(scores) == len(y_true)
            and np.isfinite(scores).all()
            and ((scores >= 0) & (scores <= 1)).all()
        ):
            if len(np.unique(y_true)) == 2:
                result["roc_auc"] = float(
                    roc_auc_score(y_true, scores)
                )

            result["brier_score"] = float(
                np.mean((scores - y_true) ** 2)
            )

            result["ece_10_bins"] = calculate_ece(
                y_true,
                scores,
            )

    return result


def load_and_validate():
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(
            f"Fresh inference file not found: {INPUT_FILE}. "
            "Run run_independent_validation.py first."
        )

    if not MANIFEST_FILE.is_file():
        raise FileNotFoundError(
            f"Validation manifest not found: {MANIFEST_FILE}"
        )

    manifest = pd.read_csv(MANIFEST_FILE)
    predictions = pd.read_csv(INPUT_FILE)

    required = {
        "model",
        "video_id",
        "video_path",
        "true_label",
        "predicted_label",
        "ai_score",
        "status",
    }

    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(
            f"Prediction file missing columns: {sorted(missing)}"
        )

    if manifest["video_id"].duplicated().any():
        raise ValueError("Duplicate IDs in validation manifest.")

    if predictions.duplicated(
        subset=["model", "video_id"]
    ).any():
        raise ValueError("Duplicate model/video predictions.")

    expected_ids = set(manifest["video_id"].astype(str))
    predictions["video_id"] = predictions["video_id"].astype(str)

    if len(expected_ids) != 39:
        raise ValueError(
            f"Expected 39 validation videos, found {len(expected_ids)}."
        )

    if len(predictions) != 39 * 4:
        raise ValueError(
            "Expected exactly 156 prediction rows "
            f"(39 videos x 4 models), found {len(predictions)}."
        )

    if not (predictions["status"] == "SUCCESS").all():
        failures = predictions[
            predictions["status"] != "SUCCESS"
        ]
        raise RuntimeError(
            "Failed inference records remain. "
            f"Failures: {len(failures)}"
        )

    if set(predictions["model"]) != set(MODELS):
        raise ValueError("Unexpected or missing model names.")

    for model in MODELS:
        group = predictions[
            predictions["model"] == model
        ]

        if set(group["video_id"]) != expected_ids:
            raise ValueError(
                f"{model} does not cover exactly the manifest videos."
            )

        if len(group) != 39:
            raise ValueError(
                f"{model} has {len(group)} rows instead of 39."
            )

    truth = manifest.set_index("video_id")["true_label"]
    predictions["true_label"] = predictions["video_id"].map(truth)

    predictions["predicted_label"] = (
        predictions["predicted_label"].astype(str).str.upper()
    )

    if not set(predictions["predicted_label"]).issubset(
        {"AI", "HUMAN"}
    ):
        raise ValueError("Invalid predicted labels remain.")

    for model in PROBABILITY_MODELS:
        group = predictions[predictions["model"] == model]
        scores = pd.to_numeric(
            group["ai_score"],
            errors="coerce",
        )

        if scores.isna().any():
            raise ValueError(
                f"{model} has missing probability scores."
            )

        if not scores.between(0, 1).all():
            raise ValueError(
                f"{model} has scores outside [0, 1]."
            )

    return predictions


def evaluate_hard_voting(predictions):
    pivot = predictions.pivot(
        index="video_id",
        columns="model",
        values="predicted_label",
    )

    ai_votes = (pivot[MODELS] == "AI").sum(axis=1)
    human_votes = (pivot[MODELS] == "HUMAN").sum(axis=1)

    truth = (
        predictions.drop_duplicates("video_id")
        .set_index("video_id")["true_label"]
    )

    output = pd.DataFrame({
        "video_id": pivot.index,
        "true_label": truth.loc[pivot.index].values,
        "ai_votes": ai_votes.values,
        "human_votes": human_votes.values,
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
    ].copy()

    total = len(output)
    coverage = len(decided) / total if total else 0.0

    result = {
        "method": "HARD_VOTING",
        "total_samples": int(total),
        "decided_samples": int(len(decided)),
        "abstained_samples": int(total - len(decided)),
        "coverage": float(coverage),
        "accuracy_on_decided": None,
        "precision_ai_on_decided": None,
        "recall_ai_on_decided": None,
        "f1_ai_on_decided": None,
        "confusion_matrix_on_decided": None,
    }

    if len(decided):
        y_true = (decided["true_label"] == "AI").astype(int)
        y_pred = (decided["predicted_label"] == "AI").astype(int)

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        )

        result.update({
            "accuracy_on_decided": float(
                accuracy_score(y_true, y_pred)
            ),
            "precision_ai_on_decided": float(
                precision_score(y_true, y_pred, zero_division=0)
            ),
            "recall_ai_on_decided": float(
                recall_score(y_true, y_pred, zero_division=0)
            ),
            "f1_ai_on_decided": float(
                f1_score(y_true, y_pred, zero_division=0)
            ),
            "confusion_matrix_on_decided": matrix.tolist(),
        })

    return result, output


def evaluate_soft_voting(predictions):
    groups = []

    for model in PROBABILITY_MODELS:
        group = predictions[
            predictions["model"] == model
        ].set_index("video_id")

        scores = pd.to_numeric(
            group["ai_score"],
            errors="coerce",
        )

        groups.append(scores.rename(model))

    aligned = pd.concat(groups, axis=1, join="inner")

    if aligned.isna().any().any():
        raise ValueError("Soft-voting score alignment failed.")

    average_score = aligned.mean(axis=1)
    predicted = np.where(
        average_score >= 0.5,
        "AI",
        "HUMAN",
    )

    truth = (
        predictions.drop_duplicates("video_id")
        .set_index("video_id")["true_label"]
        .loc[average_score.index]
    )

    output = pd.DataFrame({
        "video_id": average_score.index,
        "true_label": truth.values,
        "ai_score": average_score.values,
        "predicted_label": predicted,
    })

    output.to_csv(
        OUTPUT_DIR / "soft_voting_predictions.csv",
        index=False,
    )

    evaluation_group = output.copy()

    metrics = calculate_metrics(
        evaluation_group,
        include_probability=True,
    )

    return {
        "method": "SOFT_VOTING",
        "models": PROBABILITY_MODELS,
        "threshold": 0.5,
        "score_method": "unweighted arithmetic mean",
        "calibration_warning": (
            "Equal averaging is exploratory; the two model scores "
            "may not be calibrated or directly comparable."
        ),
        **metrics,
    }, output


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("INDEPENDENT VALIDATION - MODEL AND ENSEMBLE EVALUATION")
    print("=" * 72)

    predictions = load_and_validate()

    metrics = []
    per_video = None
    error_rows = []

    for model in MODELS:
        group = predictions[
            predictions["model"] == model
        ].sort_values("video_id").copy()

        include_probability = model in PROBABILITY_MODELS

        result = {
            "method": model,
            **calculate_metrics(group, include_probability),
        }
        metrics.append(result)

        group["correct"] = (
            group["true_label"] == group["predicted_label"]
        )

        group["error_type"] = np.where(
            group["correct"],
            "CORRECT",
            np.where(
                group["true_label"] == "AI",
                "FALSE_NEGATIVE",
                "FALSE_POSITIVE",
            ),
        )

        error_rows.append(
            group.loc[
                ~group["correct"],
                [
                    "video_id",
                    "model",
                    "true_label",
                    "predicted_label",
                    "error_type",
                    "ai_score",
                ],
            ]
        )

        current = group[
            ["video_id", "true_label", "predicted_label", "correct"]
        ].rename(columns={
            "predicted_label": f"{model}_prediction",
            "correct": f"{model}_correct",
        })

        if per_video is None:
            per_video = current
        else:
            per_video = per_video.merge(
                current,
                on=["video_id", "true_label"],
                how="inner",
                validate="one_to_one",
            )

    hard_metrics, hard_output = evaluate_hard_voting(predictions)
    soft_metrics, soft_output = evaluate_soft_voting(predictions)

    metrics.extend([hard_metrics, soft_metrics])

    per_video["models_correct"] = per_video[
        [f"{model}_correct" for model in MODELS]
    ].sum(axis=1)

    per_video["models_incorrect"] = 4 - per_video["models_correct"]

    per_video["agreement_type"] = np.where(
        per_video["models_correct"] == 4,
        "UNANIMOUS_CORRECT",
        np.where(
            per_video["models_correct"] == 0,
            "UNANIMOUS_WRONG",
            np.where(
                per_video["models_correct"] == 2,
                "TWO_VS_TWO_CORRECTNESS",
                "THREE_VS_ONE_CORRECTNESS",
            ),
        ),
    )

    per_video.to_csv(
        OUTPUT_DIR / "per_video_validation_analysis.csv",
        index=False,
    )

    errors = pd.concat(error_rows, ignore_index=True)
    errors.to_csv(
        OUTPUT_DIR / "model_errors.csv",
        index=False,
    )

    pd.DataFrame(metrics).to_csv(
        OUTPUT_DIR / "independent_metrics.csv",
        index=False,
    )

    report = {
        "dataset": "independent_validation",
        "videos": 39,
        "ai_videos": 19,
        "human_videos": 20,
        "models": metrics,
        "important_limitations": [
            "This validation set contains 39 videos after excluding "
            "one exact duplicate from the original dataset.",
            "Do not tune thresholds on this validation set.",
            "Model 1 and Model 2 scores are not treated as verified "
            "AI probabilities.",
            "Soft voting is exploratory because score calibration "
            "and comparability are not established.",
            "Results apply to this dataset and do not guarantee "
            "performance on all AI-generation methods or real footage.",
        ],
    }

    (OUTPUT_DIR / "independent_metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\nINDIVIDUAL MODEL RESULTS")
    print(
        pd.DataFrame(metrics).to_string(index=False)
    )

    print("\nHARD VOTING")
    print(
        f"Decided: {hard_metrics['decided_samples']}/"
        f"{hard_metrics['total_samples']}"
    )
    print(
        f"Abstained: {hard_metrics['abstained_samples']}"
    )
    print(f"Coverage: {hard_metrics['coverage']:.4f}")
    print(
        "Accuracy on decided:",
        hard_metrics["accuracy_on_decided"],
    )

    print("\nSOFT VOTING")
    print(
        "Accuracy:",
        soft_metrics["accuracy"],
        "| F1:",
        soft_metrics["f1_ai"],
        "| AUC:",
        soft_metrics["roc_auc"],
    )

    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\n[PASS] Independent validation evaluation completed.")


if __name__ == "__main__":
    main()