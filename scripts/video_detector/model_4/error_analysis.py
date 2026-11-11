import csv
import json
from itertools import combinations
from pathlib import Path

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


def load_predictions():
    predictions = {model: {} for model in MODELS}

    with INPUT_CSV.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["model"] not in predictions:
                continue

            predictions[row["model"]][row["video_id"]] = row

    return predictions


def main():
    print("=" * 72)
    print("PHASE 3 - TASK 4.3: CROSS-MODEL ERROR ANALYSIS")
    print("=" * 72)

    predictions = load_predictions()

    common_ids = set.intersection(
        *(set(predictions[model]) for model in MODELS)
    )

    if not common_ids:
        raise RuntimeError("No common video predictions found.")

    video_rows = []
    error_rows = []

    pairwise = {
        f"{a} vs {b}": {
            "agreements": 0,
            "comparisons": 0,
        }
        for a, b in combinations(MODELS, 2)
    }

    unanimous_count = 0
    split_count = 0

    for video_id in sorted(common_ids):
        model_rows = {
            model: predictions[model][video_id]
            for model in MODELS
        }

        first = next(iter(model_rows.values()))
        true_label = first["true_label"]

        model_predictions = {
            model: row["predicted_label"]
            for model, row in model_rows.items()
        }

        correct_count = 0
        prediction_values = list(model_predictions.values())

        for model, row in model_rows.items():
            predicted = row["predicted_label"]
            correct = predicted == true_label

            if correct:
                correct_count += 1

            error_type = ""

            if not correct:
                error_type = (
                    "FALSE_POSITIVE"
                    if true_label == "HUMAN"
                    else "FALSE_NEGATIVE"
                )

                error_rows.append({
                    "video_id": video_id,
                    "model": model,
                    "true_label": true_label,
                    "predicted_label": predicted,
                    "error_type": error_type,
                    "ai_score": row["ai_score"],
                })

        unique_predictions = set(prediction_values)

        if len(unique_predictions) == 1:
            unanimous_count += 1
            agreement_type = "UNANIMOUS"
        else:
            split_count += 1
            agreement_type = (
                "2_VS_2"
                if prediction_values.count("AI") == 2
                else "3_VS_1"
            )

        video_result = {
            "video_id": video_id,
            "true_label": true_label,
            "agreement_type": agreement_type,
            "correct_models": correct_count,
            "incorrect_models": len(MODELS) - correct_count,
        }

        for model in MODELS:
            safe_name = (
                model.lower()
                .replace(" ", "_")
                .replace("-", "_")
                .replace("+", "plus")
            )

            video_result[f"{safe_name}_prediction"] = (
                model_predictions[model]
            )

            video_result[f"{safe_name}_correct"] = (
                model_predictions[model] == true_label
            )

        video_rows.append(video_result)

    # Pairwise model agreement.
    for a, b in combinations(MODELS, 2):
        key = f"{a} vs {b}"

        agreements = sum(
            predictions[a][video_id]["predicted_label"]
            == predictions[b][video_id]["predicted_label"]
            for video_id in common_ids
        )

        pairwise[key]["agreements"] = agreements
        pairwise[key]["comparisons"] = len(common_ids)
        pairwise[key]["agreement_rate"] = (
            agreements / len(common_ids)
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with (OUTPUT_DIR / "per_video_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(video_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(video_rows)

    error_fields = [
        "video_id",
        "model",
        "true_label",
        "predicted_label",
        "error_type",
        "ai_score",
    ]

    with (OUTPUT_DIR / "model_errors.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=error_fields)
        writer.writeheader()
        writer.writerows(error_rows)

    report = {
        "comparison_samples": len(common_ids),
        "unanimous_predictions": unanimous_count,
        "disagreement_cases": split_count,
        "total_model_errors": len(error_rows),
        "pairwise_agreement": pairwise,
        "errors_by_model": {
            model: sum(
                row["model"] == model
                for row in error_rows
            )
            for model in MODELS
        },
    }

    with (OUTPUT_DIR / "agreement_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=2)

    print(f"Common videos analyzed: {len(common_ids)}")
    print(f"Unanimous predictions: {unanimous_count}")
    print(f"Disagreement cases: {split_count}")
    print(f"Total model errors: {len(error_rows)}")

    print("\nErrors by model:")
    for model, count in report["errors_by_model"].items():
        print(f"  {model}: {count}")

    print("\nPairwise agreement:")
    for name, values in pairwise.items():
        print(
            f"  {name}: "
            f"{values['agreements']}/{values['comparisons']} "
            f"({values['agreement_rate']:.2%})"
        )

    print("\nSaved:")
    print("  results/model_comparison/per_video_comparison.csv")
    print("  results/model_comparison/model_errors.csv")
    print("  results/model_comparison/agreement_summary.json")

    print("\n[PASS] Cross-model error analysis completed.")


if __name__ == "__main__":
    main()