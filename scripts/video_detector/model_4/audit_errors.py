
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

RESULTS_DIR = PROJECT_ROOT / "results" / "model_comparison"

ERRORS_FILE = RESULTS_DIR / "model_errors.csv"
VIDEO_FILE = RESULTS_DIR / "per_video_comparison.csv"

OUTPUT_DIR = RESULTS_DIR / "phase4_error_analysis"


def load_data():
    if not ERRORS_FILE.exists():
        raise FileNotFoundError(ERRORS_FILE)

    if not VIDEO_FILE.exists():
        raise FileNotFoundError(VIDEO_FILE)

    errors = pd.read_csv(ERRORS_FILE)
    videos = pd.read_csv(VIDEO_FILE)

    required_errors = {
        "video_id",
        "model",
        "true_label",
        "predicted_label",
        "error_type",
    }

    required_videos = {
        "video_id",
        "true_label",
        "agreement_type",
        "correct_models",
        "incorrect_models",
    }

    if not required_errors.issubset(errors.columns):
        raise ValueError(
            f"Missing error columns: "
            f"{required_errors - set(errors.columns)}"
        )

    if not required_videos.issubset(videos.columns):
        raise ValueError(
            f"Missing video columns: "
            f"{required_videos - set(videos.columns)}"
        )

    return errors, videos


def analyze_model_errors(errors):
    summary = (
        errors.groupby(["model", "error_type"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    for column in ["FALSE_NEGATIVE", "FALSE_POSITIVE"]:
        if column not in summary.columns:
            summary[column] = 0

    summary["total_errors"] = (
        summary["FALSE_NEGATIVE"]
        + summary["FALSE_POSITIVE"]
    )

    summary = summary.sort_values(
        "total_errors",
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "model_error_summary.csv",
        index=False,
    )

    return summary


def analyze_difficult_videos(errors, videos):
    frequency = (
        errors.groupby("video_id")
        .agg(
            error_count=("model", "count"),
            affected_models=(
                "model",
                lambda values: " | ".join(sorted(set(values))),
            ),
            error_types=(
                "error_type",
                lambda values: " | ".join(sorted(set(values))),
            ),
        )
        .reset_index()
    )

    result = videos.merge(
        frequency,
        on="video_id",
        how="left",
    )

    result["error_count"] = (
        result["error_count"].fillna(0).astype(int)
    )

    result["affected_models"] = (
        result["affected_models"].fillna("")
    )

    result["error_types"] = (
        result["error_types"].fillna("")
    )

    result = result.sort_values(
        ["error_count", "incorrect_models"],
        ascending=[False, False],
    )

    result.to_csv(
        OUTPUT_DIR / "difficult_videos.csv",
        index=False,
    )

    return result


def analyze_consensus(videos):
    unanimous_wrong = videos[
        (videos["agreement_type"] == "UNANIMOUS")
        & (videos["incorrect_models"] == 4)
    ].copy()

    unanimous_correct = videos[
        (videos["agreement_type"] == "UNANIMOUS")
        & (videos["correct_models"] == 4)
    ].copy()

    unanimous_wrong.to_csv(
        OUTPUT_DIR / "unanimous_wrong_videos.csv",
        index=False,
    )

    unanimous_correct.to_csv(
        OUTPUT_DIR / "unanimous_correct_videos.csv",
        index=False,
    )

    return unanimous_wrong, unanimous_correct


def analyze_error_types(errors):
    result = (
        errors.groupby(["true_label", "error_type"])
        .size()
        .reset_index(name="count")
    )

    result.to_csv(
        OUTPUT_DIR / "error_type_distribution.csv",
        index=False,
    )

    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PHASE 4 - TASK 5.1: DEEP ERROR INVESTIGATION")
    print("=" * 72)

    errors, videos = load_data()

    print(f"Total errors: {len(errors)}")
    print(f"Videos analyzed: {len(videos)}")

    model_summary = analyze_model_errors(errors)

    difficult = analyze_difficult_videos(
        errors,
        videos,
    )

    wrong, correct = analyze_consensus(videos)

    error_types = analyze_error_types(errors)

    print("\nMODEL ERROR SUMMARY")
    print(model_summary.to_string(index=False))

    print("\nMOST DIFFICULT VIDEOS")
    print(
        difficult[
            [
                "video_id",
                "true_label",
                "error_count",
                "agreement_type",
            ]
        ].head(10).to_string(index=False)
    )

    print("\nCONSENSUS ANALYSIS")
    print(f"Unanimously wrong: {len(wrong)}")
    print(f"Unanimously correct: {len(correct)}")

    print("\nERROR TYPE DISTRIBUTION")
    print(error_types.to_string(index=False))

    print("\nGenerated files:")
    for path in sorted(OUTPUT_DIR.glob("*.csv")):
        print(f"  {path.relative_to(PROJECT_ROOT)}")

    print("\n[PASS] Deep error investigation completed.")


if __name__ == "__main__":
    main()