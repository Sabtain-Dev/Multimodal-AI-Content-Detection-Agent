
from pathlib import Path
import hashlib
import math
import random

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_DIR = PROJECT_ROOT / "data"
SOURCE_DIRS = {
    "AI": DATASET_DIR / "ai",
    "HUMAN": DATASET_DIR / "human",
}
VALIDATION_FRACTION = 0.20
SPLIT_SEED = 42

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "validation"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "validation_manifest.csv"
)

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
}


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def discover_source_videos():
    videos = {}

    for label, directory in SOURCE_DIRS.items():
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Dataset directory not found: {directory}"
            )

        videos[label] = sorted(
            path
            for path in directory.rglob("*")
            if path.is_file()
            and path.suffix.lower() in VIDEO_EXTENSIONS
        )

        if len(videos[label]) < 2:
            raise RuntimeError(
                f"At least two {label} videos are required to create "
                f"a holdout while leaving data in the source split: "
                f"{directory}"
            )

    return videos


def main():
    print("=" * 72)
    print("PHASE 4 - TASK 5.3: VALIDATION DATASET PREPARATION")
    print("=" * 72)

    videos_by_label = discover_source_videos()
    rng = random.Random(SPLIT_SEED)
    records = []
    hashes = {}

    for label, paths in videos_by_label.items():
        hashed_videos = []

        for path in paths:
            digest = sha256_file(path)

            if digest in hashes:
                raise RuntimeError(
                    "Duplicate video content found in the source dataset: "
                    f"{path.relative_to(PROJECT_ROOT)} and "
                    f"{hashes[digest].relative_to(PROJECT_ROOT)}"
                )

            hashes[digest] = path
            hashed_videos.append((path, digest))

        holdout_count = max(
            1,
            math.ceil(len(hashed_videos) * VALIDATION_FRACTION),
        )
        if holdout_count >= len(hashed_videos):
            raise RuntimeError(
                f"Cannot reserve {holdout_count} {label} videos from "
                f"{len(hashed_videos)} source videos."
            )

        holdout = set(rng.sample(hashed_videos, holdout_count))

        for path, digest in hashed_videos:
            if (path, digest) not in holdout:
                continue

            records.append({
                "video_id": path.relative_to(DATASET_DIR).as_posix(),
                "video_path": str(path),
                "true_label": label,
                "sha256": digest,
                "status": "READY",
                "split": "stratified_holdout",
                "split_seed": SPLIT_SEED,
            })

    manifest = pd.DataFrame(records)

    ai_count = int(
        (manifest["true_label"] == "AI").sum()
    )

    human_count = int(
        (manifest["true_label"] == "HUMAN").sum()
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUTPUT_FILE, index=False)

    print(f"\nValidation videos: {len(manifest)}")
    print(f"AI videos: {ai_count}")
    print(f"Human videos: {human_count}")
    print(f"Holdout fraction per class: {VALIDATION_FRACTION:.0%}")
    print(f"Random seed: {SPLIT_SEED}")

    print(f"\nManifest: {OUTPUT_FILE}")

    if ai_count == 0 or human_count == 0:
        print(
            "\n[WARNING] Both classes are required "
            "for meaningful binary classification evaluation."
        )
    else:
        print(
            "\n[PASS] Stratified holdout manifest generated. "
            "The holdout comes from the existing evaluation dataset "
            "and is not independent validation data."
        )


if __name__ == "__main__":
    main()