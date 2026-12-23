from pathlib import Path
import hashlib
import json

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = PROJECT_ROOT / "data"

SOURCE_DIRS = {
    "AI": DATASET_DIR / "ai",
    "HUMAN": DATASET_DIR / "human",
}

VALIDATION_DIRS = {
    "AI": DATASET_DIR / "validation" / "ai",
    "HUMAN": DATASET_DIR / "validation" / "human",
}

OUTPUT_DIR = PROJECT_ROOT / "results" / "validation"
OUTPUT_FILE = OUTPUT_DIR / "validation_manifest.csv"
AUDIT_FILE = OUTPUT_DIR / "validation_dataset_audit.json"

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv", ".webm"
}


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def discover_videos(directory):
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {directory}"
        )

    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def build_original_hash_index():
    original_hashes = {}

    for label, directory in SOURCE_DIRS.items():
        videos = discover_videos(directory)

        if not videos:
            raise RuntimeError(
                f"No original {label} videos found in {directory}"
            )

        for path in videos:
            digest = sha256_file(path)

            if digest in original_hashes:
                raise RuntimeError(
                    "Duplicate content already exists in the "
                    "original dataset:\n"
                    f"{path}\n"
                    f"{original_hashes[digest]}"
                )

            original_hashes[digest] = path

    return original_hashes


def main():
    print("=" * 72)
    print("TASK 5.5: INDEPENDENT VALIDATION DATASET PREPARATION")
    print("=" * 72)

    original_hashes = build_original_hash_index()

    records = []
    validation_hashes = {}
    excluded_duplicates = []

    for label, directory in VALIDATION_DIRS.items():
        videos = discover_videos(directory)

        if not videos:
            raise RuntimeError(
                f"No validation {label} videos found in {directory}"
            )

        print(f"{label} validation videos: {len(videos)}")

        for path in videos:
            digest = sha256_file(path)
            video_id = (
                "validation/"
                + path.relative_to(
                    DATASET_DIR / "validation"
                ).as_posix()
            )

            if digest in original_hashes:
                duplicate_of = original_hashes[digest]
                reason = "matches_original_dataset"

            elif digest in validation_hashes:
                duplicate_of = validation_hashes[digest]
                reason = "duplicates_validation_video"
            else:
                duplicate_of = None
                reason = None

            if duplicate_of is not None:
                excluded_duplicates.append({
                    "video_id": video_id,
                    "video_path": str(path.resolve()),
                    "duplicate_of": str(duplicate_of.resolve()),
                    "reason": reason,
                })
                print(
                    f"[EXCLUDED] {path} is an exact duplicate of "
                    f"{duplicate_of}"
                )
                continue

            validation_hashes[digest] = path

            records.append({
                "video_id": video_id,
                "video_path": str(path.resolve()),
                "true_label": label,
                "sha256": digest,
                "file_size_bytes": path.stat().st_size,
                "status": "READY",
                "split": "independent_validation",
            })

    manifest = pd.DataFrame(records)

    ai_count = int(
        (manifest["true_label"] == "AI").sum()
    )
    human_count = int(
        (manifest["true_label"] == "HUMAN").sum()
    )

    if ai_count == 0 or human_count == 0:
        raise RuntimeError(
            "Both AI and HUMAN validation classes are required."
        )

    if manifest["video_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate video IDs found in validation manifest."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUTPUT_FILE, index=False)

    duplicate_check_status = (
        "PASSED_WITH_DUPLICATES_EXCLUDED"
        if excluded_duplicates
        else "PASSED"
    )
    audit = {
        "dataset_type": "independent_validation",
        "validation_videos": len(manifest),
        "ai_videos": ai_count,
        "human_videos": human_count,
        "original_videos_checked": len(original_hashes),
        "exact_duplicate_check": duplicate_check_status,
        "validation_internal_duplicate_check": "PASSED",
        "excluded_duplicate_videos": len(excluded_duplicates),
        "excluded_duplicates": excluded_duplicates,
        "sha256_scope": (
            "Byte-identical files only; re-encoded or "
            "visually similar duplicates require additional checks."
        ),
        "manifest": str(OUTPUT_FILE.relative_to(PROJECT_ROOT)),
    }

    with AUDIT_FILE.open("w", encoding="utf-8") as file:
        json.dump(audit, file, indent=4)

    print("\nVALIDATION DATASET SUMMARY")
    print(f"Total videos: {len(manifest)}")
    print(f"AI videos: {ai_count}")
    print(f"HUMAN videos: {human_count}")
    print(
        f"Original dataset videos checked: "
        f"{len(original_hashes)}"
    )
    print(f"Exact duplicate check: {duplicate_check_status}")
    print("Internal duplicate check: PASSED")
    print(
        f"Duplicate validation videos excluded: "
        f"{len(excluded_duplicates)}"
    )

    print(f"\nManifest: {OUTPUT_FILE}")
    print(f"Audit: {AUDIT_FILE}")

    print(
        "\n[PASS] Independent validation manifest generated."
    )


if __name__ == "__main__":
    main()