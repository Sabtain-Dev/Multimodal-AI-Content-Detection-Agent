from types import SimpleNamespace

import pytest

from src.agent.modality_router import detect_modality
from src.agent.multimodal_agent import MultimodalAgent


def test_router_supported_extensions(tmp_path):
    cases = {
        "sample.txt": "text",
        "sample.MD": "text",
        "sample.png": "image",
        "sample.WAV": "audio",
    }
    for filename, expected in cases.items():
        path = tmp_path / filename
        path.write_bytes(b"test")
        assert detect_modality(str(path)) == expected


def test_router_rejects_video(tmp_path):
    path = tmp_path / "sample.mp4"
    path.write_bytes(b"video")
    with pytest.raises(ValueError, match="Unsupported modality"):
        detect_modality(str(path))


def test_router_rejects_directory(tmp_path):
    with pytest.raises(ValueError, match="not a file"):
        detect_modality(str(tmp_path))


def test_router_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        detect_modality(str(tmp_path / "missing.txt"))


def test_text_response_has_versioned_schema(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("sample text", encoding="utf-8")

    text_result = SimpleNamespace(
        final_prediction="likely_human",
        votes_ai=2,
        votes_human=1,
        agreement_strength="Moderate",
        warning="short text",
        tmr=SimpleNamespace(
            model_name="tmr", prediction="likely_ai_generated",
            ai_score=0.8, human_score=0.2, threshold_used=0.7
        ),
        multilingual=SimpleNamespace(
            model_name="multi", prediction="likely_ai_generated",
            ai_score=0.7, human_score=0.3, threshold_used=0.5
        ),
        gradient=SimpleNamespace(
            model_name="gradient", prediction="likely_human",
            ai_score=0.2, human_score=0.8, threshold_used=0.5
        ),
    )
    agent = MultimodalAgent(
        text_detector=SimpleNamespace(detect=lambda _text: text_result)
    )

    result = agent.detect(str(path))

    assert result["schema_version"] == "1.0"
    assert result["status"] == "success"
    assert result["modality"] == "text"
    assert result["prediction"]["label"] == "HUMAN"
    assert result["prediction"]["score_semantics"] == (
        "mean_of_model_ai_scores_not_calibrated"
    )
    assert len(result["models"]) == 3
    assert result["confidence"]["indicator"] is None
    assert result["confidence"]["agreement_strength"] == "Moderate"
    assert result["warnings"] == ["short text"]
    assert result["error"] is None
    # Legacy aliases remain available.
    assert result["label"] == "HUMAN"
    assert result["file_name"] == "sample.txt"


def test_image_response_includes_thresholds_and_model_evidence(tmp_path):
    path = tmp_path / "sample.png"
    path.write_bytes(b"precomputed-score-test")
    image_result = {
        "label": "AI",
        "model_score": 0.82,
        "confidence_indicator": "Moderate",
        "model_1": {"name": "m1", "label": "HUMAN", "score": 0.3},
        "model_2": {"name": "m2", "label": "AI", "score": 0.82},
        "models_agree": False,
        "decision_mode": "model_2_primary_fallback",
    }
    fake_image_detector = SimpleNamespace(
        m1_threshold=0.70,
        m2_threshold=0.50,
        predict=lambda **_kwargs: image_result,
    )
    agent = MultimodalAgent(image_detector=fake_image_detector)

    result = agent.detect(str(path), image_m1_score=0.3, image_m2_score=0.82)

    assert result["status"] == "success"
    assert result["prediction"]["label"] == "AI"
    assert result["prediction"]["ai_score"] == pytest.approx(0.82)
    assert result["ensemble"]["models_agree"] is False
    assert result["thresholds"]["model_2_ai_score"] == 0.50
    assert result["warnings"]


def test_audio_response_preserves_model_telemetry(tmp_path):
    path = tmp_path / "sample.wav"
    path.write_bytes(b"audio-test")
    audio_result = {
        "label": "HUMAN",
        "model_score": 0.95,
        "confidence_indicator": "Moderate",
        "model_1": {
            "name": "m1", "raw_label": "REAL",
            "normalized_label": "HUMAN", "score": 0.9, "ai_score": 0.1
        },
        "model_2": {
            "name": "m2", "raw_label": "LABEL_0",
            "normalized_label": "AI", "score": 0.95, "ai_score": 0.95
        },
        "models_agree": False,
        "primary_agrees_with_final": False,
        "decision_model": "m2",
        "decision_threshold": 0.90,
    }
    agent = MultimodalAgent(
        audio_detector=SimpleNamespace(predict=lambda _path: audio_result)
    )

    result = agent.detect(str(path))

    assert result["status"] == "success"
    assert result["prediction"]["label"] == "HUMAN"
    assert result["prediction"]["ai_score"] == pytest.approx(0.05)
    assert len(result["models"]) == 2
    assert result["ensemble"]["primary_agrees_with_final"] is False
    assert result["thresholds"]["model_2_ai_score"] == 0.90
    assert len(result["warnings"]) == 2


def test_errors_are_structured_by_default(tmp_path):
    result = MultimodalAgent().detect(str(tmp_path / "missing.txt"))
    assert result["status"] == "error"
    assert result["prediction"] is None
    assert result["error"]["type"] == "FileNotFoundError"


def test_raise_errors_preserves_exception_behavior(tmp_path):
    with pytest.raises(FileNotFoundError):
        MultimodalAgent().detect(
            str(tmp_path / "missing.txt"),
            raise_errors=True,
        )