import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.multimodal_agent import MultimodalAgent


def validate_response(result, expected_modality):
    assert result["status"] == "success", result
    assert result["schema_version"] == "1.0"
    assert result["modality"] == expected_modality

    # Common response fields
    assert isinstance(result["input"], dict)
    assert isinstance(result["prediction"], dict)
    assert isinstance(result["confidence"], dict)
    assert isinstance(result["models"], list)
    assert isinstance(result["ensemble"], dict)
    assert isinstance(result["thresholds"], dict)
    assert isinstance(result["warnings"], list)
    assert isinstance(result["limitations"], list)
    assert result["error"] is None

    # Prediction validation
    assert result["prediction"]["label"] in {"AI", "HUMAN"}
    assert isinstance(result["prediction"]["score"], (int, float))
    assert isinstance(result["prediction"]["ai_score"], (int, float))
    assert 0.0 <= result["prediction"]["score"] <= 1.0
    assert 0.0 <= result["prediction"]["ai_score"] <= 1.0

    # Legacy aliases
    assert result["label"] == result["prediction"]["label"]
    assert result["file_name"] == result["input"]["file_name"]

    # Ensure the result can be serialized for an API/UI.
    json.dumps(result)

    print(f"\n{expected_modality.upper()} WORKFLOW: PASS")
    print("Final label:", result["prediction"]["label"])
    print("Score:", result["prediction"]["score"])
    print("AI score:", result["prediction"]["ai_score"])
    print("Models:", len(result["models"]))
    print("Warnings:", result["warnings"])


def main():
    agent = MultimodalAgent()

    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)

        # 1. TEXT INPUT
        text_path = root / "sample.txt"
        text_path.write_text(
            """
            Artificial intelligence systems can generate text.
            A detector evaluates linguistic patterns and model outputs.
            The final classification depends on the configured ensemble.
            """,
            encoding="utf-8",
        )

        text_result = agent.detect(str(text_path))
        validate_response(text_result, "text")

        # 2. IMAGE INPUT
        image_path = root / "sample.png"
        Image.new("RGB", (224, 224), (120, 120, 120)).save(image_path)

        image_result = agent.detect(str(image_path))
        validate_response(image_result, "image")

        # 3. AUDIO INPUT
        # Replace this with a real supported audio sample.
        audio_path = Path(
            "scripts/audio_detector/dev/samples/AI.mp3"
        )

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio test sample not found: {audio_path}"
            )

        audio_result = agent.detect(str(audio_path))
        validate_response(audio_result, "audio")

        # 4. REPEATED REQUESTS THROUGH THE SAME AGENT
        # This checks that the agent remains usable after previous requests.
        second_text_result = agent.detect(str(text_path))
        validate_response(second_text_result, "text")

        print("\nALL END-TO-END WORKFLOW CHECKS PASSED")


if __name__ == "__main__":
    main()