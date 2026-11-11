import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

AI_DIR = PROJECT_ROOT / "data" / "ai"
HUMAN_DIR = PROJECT_ROOT / "data" / "human"

INPUTS = {
    "Model 1 - VideoMAE": PROJECT_ROOT / "results" / "video_evaluation_report.csv",
    "Model 2 - CommunityForensics": PROJECT_ROOT / "results" / "model2_evaluation.csv",
    "Model 3 - VideoMAE-K400 + V-PVP": PROJECT_ROOT / "results" / "model3_evaluation.csv",
    "Model 4 - AEGIS": PROJECT_ROOT / "results" / "model4_evaluation.csv",
}

OUTPUT_DIR = PROJECT_ROOT / "results" / "model_comparison"
OUTPUT_CSV = OUTPUT_DIR / "normalized_predictions.csv"
OUTPUT_JSON = OUTPUT_DIR / "normalization_audit.json"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

PATH_COLUMNS = (
    "video_path", "file_path", "filepath", "path",
    "video", "filename", "file_name",
)

PREDICTION_COLUMNS = (
    "predicted_class", "predicted_label",
    "prediction", "predicted", "label",
)

# Only columns explicitly representing an AI probability are accepted.
# In particular, model_score is deliberately excluded.
AI_SCORE_COLUMNS = (
    "ai_probability", "ai_score", "ai_prob",
    "probability_ai", "prob_ai",
    "fake_probability", "fake_prob", "score_ai",
)

STATUS_COLUMNS = ("status", "processing_status")

LABEL_MAP = {
    "AI": "AI",
    "HUMAN": "HUMAN",
    "1": "AI",
    "0": "HUMAN",
    "FAKE": "AI",
    "REAL": "HUMAN",
    "SYNTHETIC": "AI",
    "GENUINE": "HUMAN",
}


def find_column(fieldnames, candidates, required=False):
    lookup = {name.strip().lower(): name for name in fieldnames if name}

    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]

    if required:
        raise ValueError(
            f"Required column not found. "
            f"Expected one of: {candidates}. "
            f"Available columns: {fieldnames}"
        )

    return None


def normalize_label(value):
    if value is None:
        raise ValueError("Prediction label is empty.")

    label = str(value).strip().upper()

    if label not in LABEL_MAP:
        raise ValueError(
            f"Unsupported prediction label: {value!r}. "
            f"Expected AI/HUMAN or an equivalent label."
        )

    return LABEL_MAP[label]


def discover_dataset():
    dataset = {}

    for folder, label in ((AI_DIR, "AI"), (HUMAN_DIR, "HUMAN")):
        if not folder.exists():
            raise FileNotFoundError(f"Dataset folder not found: {folder}")

        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                relative = path.relative_to(folder.parent).as_posix().lower()

                if relative in dataset:
                    raise ValueError(f"Duplicate dataset video: {relative}")

                dataset[relative] = {
                    "video_path": str(path),
                    "true_label": label,
                }

    return dataset


def resolve_video_id(raw_path, dataset):
    if not raw_path:
        raise ValueError("Video path/filename is empty.")

    normalized = str(raw_path).strip().replace("\\", "/")
    parts = [part.lower() for part in normalized.split("/") if part]

    # Prefer a path containing the ai/ or human/ directory.
    for index, part in enumerate(parts):
        if part in {"ai", "human"} and index + 1 < len(parts):
            candidate = "/".join(parts[index:])

            if candidate in dataset:
                return candidate

    # A filename-only match is allowed only when it is unique.
    filename = parts[-1] if parts else ""

    matches = [
        video_id for video_id in dataset
        if video_id.split("/")[-1] == filename
    ]

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous filename {filename!r}; "
            f"the result must include its ai/ or human/ directory."
        )

    raise ValueError(f"Video not found in dataset: {raw_path}")


def read_model_results(model_name, csv_path, dataset):
    if not csv_path.exists():
        raise FileNotFoundError(f"{model_name} result file missing: {csv_path}")

    normalized_rows = []
    audit = {
        "file": str(csv_path.relative_to(PROJECT_ROOT)),
        "input_rows": 0,
        "successful_predictions": 0,
        "failed_rows": 0,
        "columns": [],
        "errors": [],
    }

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError(f"{model_name}: CSV has no header.")

        audit["columns"] = reader.fieldnames

        path_col = find_column(reader.fieldnames, PATH_COLUMNS, required=True)
        pred_col = find_column(
            reader.fieldnames, PREDICTION_COLUMNS, required=True
        )
        score_col = find_column(reader.fieldnames, AI_SCORE_COLUMNS)
        status_col = find_column(reader.fieldnames, STATUS_COLUMNS)
        true_col = find_column(
            reader.fieldnames,
            ("true_label", "actual_label", "ground_truth", "target"),
        )

        seen = set()

        for row_number, row in enumerate(reader, start=2):
            audit["input_rows"] += 1

            try:
                video_id = resolve_video_id(row.get(path_col), dataset)

                if video_id in seen:
                    raise ValueError(f"Duplicate prediction for {video_id}")

                seen.add(video_id)

                true_label = dataset[video_id]["true_label"]

                # Check the CSV's label against the dataset directory.
                if true_col and row.get(true_col):
                    csv_label = normalize_label(row[true_col])

                    if csv_label != true_label:
                        raise ValueError(
                            f"Ground-truth mismatch for {video_id}: "
                            f"CSV={csv_label}, dataset={true_label}"
                        )

                status = (
                    str(row.get(status_col, "SUCCESS")).strip().upper()
                    if status_col else "SUCCESS"
                )

                if status and not (
                    status == "SUCCESS"
                    or status.startswith("SUCCESS ")
                ):
                    raise ValueError(f"Processing status: {status}")

                predicted_label = normalize_label(row.get(pred_col))

                ai_score = None

                if score_col and row.get(score_col) not in ("", None):
                    ai_score = float(row[score_col])

                    if not 0.0 <= ai_score <= 1.0:
                        raise ValueError(
                            f"AI probability outside [0, 1]: {ai_score}"
                        )

                normalized_rows.append({
                    "model": model_name,
                    "video_id": video_id,
                    "video_path": dataset[video_id]["video_path"],
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "ai_score": ai_score,
                    "status": "SUCCESS",
                })

                audit["successful_predictions"] += 1

            except Exception as exc:
                audit["failed_rows"] += 1
                audit["errors"].append({
                    "row": row_number,
                    "error": str(exc),
                })

    return normalized_rows, audit


def main():
    print("=" * 72)
    print("PHASE 3 - TASK 4.1: PREDICTION AUDIT AND NORMALIZATION")
    print("=" * 72)

    dataset = discover_dataset()

    print(f"Dataset videos: {len(dataset)}")
    print(f"AI videos: {sum(v['true_label'] == 'AI' for v in dataset.values())}")
    print(f"Human videos: {sum(v['true_label'] == 'HUMAN' for v in dataset.values())}")

    if len(dataset) != 40:
        raise RuntimeError(
            f"Expected 40 videos, found {len(dataset)}. "
            "Resolve the dataset difference before comparison."
        )

    all_rows = []
    audits = {}

    for model_name, csv_path in INPUTS.items():
        print(f"\nAuditing: {model_name}")

        rows, audit = read_model_results(model_name, csv_path, dataset)

        all_rows.extend(rows)
        audits[model_name] = audit

        print(f"  Input rows: {audit['input_rows']}")
        print(f"  Successful: {audit['successful_predictions']}")
        print(f"  Failed: {audit['failed_rows']}")

        if audit["errors"]:
            print(f"  First error: {audit['errors'][0]}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "model",
        "video_id",
        "video_path",
        "true_label",
        "predicted_label",
        "ai_score",
        "status",
    ]

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    audit_report = {
        "dataset_videos": len(dataset),
        "expected_models": len(INPUTS),
        "normalized_rows": len(all_rows),
        "models": audits,
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(audit_report, file, indent=2)

    print("\n" + "=" * 72)
    print("NORMALIZATION SUMMARY")
    print("=" * 72)

    for model_name, audit in audits.items():
        count = audit["successful_predictions"]
        print(f"{model_name}: {count}/40 successful")

    print(f"\nNormalized CSV: {OUTPUT_CSV}")
    print(f"Audit JSON: {OUTPUT_JSON}")

    if any(a["failed_rows"] for a in audits.values()):
        raise SystemExit(
            "\n[WARNING] Some predictions could not be normalized. "
            "Inspect normalization_audit.json before continuing."
        )

    print("\n[PASS] All four model result files normalized successfully.")


if __name__ == "__main__":
    main()