
"""Run AEGIS inference on one AI video and one human video."""

import argparse
import json
from pathlib import Path

from scripts.video_detector.model_4.inference_utils import (
    MODEL4_DIR,
    PROJECT_ROOT,
    PROBABILITY_KEYS,
    THRESHOLD,
    analyze_video,
    load_aegis_model,
    resolve_device,
)


OUTPUT_DIR = PROJECT_ROOT / "results" / "model4_single_inference"

TEST_VIDEOS = {
    "AI": PROJECT_ROOT / "data" / "ai" / "1.mp4",
    "HUMAN": PROJECT_ROOT / "data" / "human" / "1.mp4",
}


def main():
    parser = argparse.ArgumentParser(
        description="AEGIS single-video inference test"
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)

    print("=" * 70)
    print("AEGIS - SINGLE VIDEO INFERENCE")
    print("=" * 70)
    print(f"Model directory: {MODEL4_DIR}")
    print(f"Device: {device}")
    print(f"Threshold: {THRESHOLD}")

    for label, path in TEST_VIDEOS.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Required test video does not exist: {path}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = load_aegis_model(device)

    all_results = []

    for label, video_path in TEST_VIDEOS.items():
        print("\n" + "=" * 70)
        print(f"Testing {label} video: {video_path.name}")
        print("=" * 70)

        result = analyze_video(video_path, model, device)
        outputs = result["model_outputs"]

        ai_probability = float(outputs["ai_probability"])

        predicted_label = int(ai_probability >= THRESHOLD)

        result["expected_label"] = 1 if label == "AI" else 0
        result["expected_class"] = label
        result["predicted_label"] = predicted_label
        result["predicted_class"] = (
            "AI" if predicted_label == 1 else "HUMAN"
        )
        result["threshold"] = THRESHOLD

        print(f"Expected class: {label}")
        print(f"Predicted class: {result['predicted_class']}")
        print(f"AI probability: {ai_probability:.6f}")

        print("\nSeven probability scores:")

        for key in PROBABILITY_KEYS:
            print(f"  {key:28s}: {float(outputs[key]):.6f}")

        print("\nAdditional diagnostics:")

        for key in ("disagreement", "smoothness", "speed_mean", "jerk_mean"):
            print(f"  {key:28s}: {float(outputs[key]):.6f}")

        print("\nTiming:")
        print(f"  Preprocessing: {result['preprocessing_sec']:.3f}s")
        print(f"  Inference:     {result['inference_sec']:.3f}s")
        print(f"  Total:         {result['total_sec']:.3f}s")

        output_path = OUTPUT_DIR / f"{label.lower()}_1.json"

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2, ensure_ascii=False)

        print(f"\n[PASS] Result saved: {output_path}")

        all_results.append(result)

    summary_path = OUTPUT_DIR / "summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("SINGLE VIDEO INFERENCE COMPLETED.")
    print("=" * 70)
    print(f"Saved results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()