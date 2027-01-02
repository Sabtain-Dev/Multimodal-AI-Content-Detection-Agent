"""Tests for deterministic LangGraph multimodal orchestration."""

from pathlib import Path
from typing import Any, Dict, Optional

import pytest

from src.agent.langgraph_agent import LangGraphDetectionAgent


def make_success_response(
    file_path: str,
    modality: str,
) -> Dict[str, Any]:
    """Build a representative standardized detector response."""

    return {
        "schema_version": "1.0",
        "status": "success",
        "modality": modality,
        "input": {
            "file_name": Path(file_path).name,
            "file_extension": Path(file_path).suffix.lower(),
            "mime_type": None,
        },
        "prediction": {
            "label": "AI",
            "score": 0.82,
            "ai_score": 0.82,
            "score_semantics": "test_score_not_calibrated",
        },
        "confidence": {
            "indicator": "Moderate",
            "basis": "test",
            "calibrated": False,
        },
        "models": [
            {
                "name": "test_model_1",
                "label": "AI",
                "ai_score": 0.82,
            },
            {
                "name": "test_model_2",
                "label": "HUMAN",
                "ai_score": 0.31,
            },
        ],
        "ensemble": {
            "models_agree": False,
            "decision_rule": "test_disagreement_policy",
        },
        "thresholds": {
            "model_1": 0.70,
            "model_2": 0.50,
        },
        "warnings": [
            "Test models disagree."
        ],
        "limitations": [
            "Test confidence is not calibrated."
        ],
        "error": None,
        "details": {
            "model_1": {
                "label": "AI",
                "score": 0.82,
            },
            "model_2": {
                "label": "HUMAN",
                "score": 0.31,
            },
        },
        "label": "AI",
        "score": 0.82,
        "confidence_indicator": "Moderate",
        "file_name": Path(file_path).name,
    }


class FakeDetectorAgent:
    """Fake implementation of the existing detector-agent interface."""

    def __init__(self):
        self.calls = []

        self._text_detector = None
        self._image_detector = None
        self._audio_detector = None

    def detect(
        self,
        file_path: str,
        text_content: Optional[str] = None,
        *,
        raise_errors: bool = False,
    ) -> Dict[str, Any]:
        path = Path(file_path)

        modality = {
            ".txt": "text",
            ".md": "text",
            ".csv": "text",
            ".jpg": "image",
            ".jpeg": "image",
            ".png": "image",
            ".webp": "image",
            ".wav": "audio",
            ".mp3": "audio",
            ".ogg": "audio",
            ".m4a": "audio",
            ".flac": "audio",
        }.get(path.suffix.lower())

        self.calls.append(
            {
                "file_path": file_path,
                "text_content": text_content,
                "modality": modality,
            }
        )

        if modality is None:
            raise ValueError("Unsupported modality.")

        return make_success_response(
            file_path=file_path,
            modality=modality,
        )


class FailingDetectorAgent:
    """Fake detector that raises an inference exception."""

    def detect(
        self,
        file_path: str,
        text_content: Optional[str] = None,
        *,
        raise_errors: bool = False,
    ):
        raise RuntimeError("Simulated detector failure.")


class InvalidDetectorAgent:
    """Fake detector returning an invalid response."""

    def detect(
        self,
        file_path: str,
        text_content: Optional[str] = None,
        *,
        raise_errors: bool = False,
    ):
        return {
            "status": "success",
            "modality": "text",
            "prediction": {
                "label": "UNKNOWN",
            },
        }


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

@pytest.fixture
def fake_agent():
    return FakeDetectorAgent()


@pytest.fixture
def graph_agent(fake_agent):
    return LangGraphDetectionAgent(
        detector_agent=fake_agent,
    )


def create_input_file(
    tmp_path,
    filename: str,
) -> str:
    """Create a temporary input file."""

    path = tmp_path / filename
    path.write_bytes(b"test input data")

    return str(path)


# ---------------------------------------------------------
# Graph construction
# ---------------------------------------------------------

def test_langgraph_agent_builds_compiled_graph():
    """The agent must expose a compiled LangGraph workflow."""

    agent = LangGraphDetectionAgent(
        detector_agent=FakeDetectorAgent(),
    )

    assert agent.graph is not None
    assert callable(agent.graph.invoke)


# ---------------------------------------------------------
# Text routing
# ---------------------------------------------------------

def test_langgraph_routes_text_correctly(
    graph_agent,
    fake_agent,
    tmp_path,
):
    file_path = create_input_file(
        tmp_path,
        "sample.txt",
    )

    result = graph_agent.detect(
        file_path,
        text_content="This is a test sentence.",
    )

    assert result["status"] == "success"
    assert result["modality"] == "text"

    assert len(fake_agent.calls) == 1
    assert fake_agent.calls[0]["modality"] == "text"

    assert (
        fake_agent.calls[0]["text_content"]
        == "This is a test sentence."
    )


# ---------------------------------------------------------
# Image routing
# ---------------------------------------------------------

def test_langgraph_routes_image_correctly(
    graph_agent,
    fake_agent,
    tmp_path,
):
    file_path = create_input_file(
        tmp_path,
        "sample.png",
    )

    result = graph_agent.detect(file_path)

    assert result["status"] == "success"
    assert result["modality"] == "image"

    assert len(fake_agent.calls) == 1
    assert fake_agent.calls[0]["modality"] == "image"


# ---------------------------------------------------------
# Audio routing
# ---------------------------------------------------------

def test_langgraph_routes_audio_correctly(
    graph_agent,
    fake_agent,
    tmp_path,
):
    file_path = create_input_file(
        tmp_path,
        "sample.wav",
    )

    result = graph_agent.detect(file_path)

    assert result["status"] == "success"
    assert result["modality"] == "audio"

    assert len(fake_agent.calls) == 1
    assert fake_agent.calls[0]["modality"] == "audio"


# ---------------------------------------------------------
# Evidence preservation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "filename,modality",
    [
        ("sample.txt", "text"),
        ("sample.png", "image"),
        ("sample.wav", "audio"),
    ],
)
def test_langgraph_preserves_detector_evidence(
    graph_agent,
    tmp_path,
    filename,
    modality,
):
    file_path = create_input_file(
        tmp_path,
        filename,
    )

    result = graph_agent.detect(file_path)

    assert result["modality"] == modality

    assert result["prediction"]["label"] == "AI"
    assert result["prediction"]["ai_score"] == 0.82

    assert len(result["models"]) == 2

    assert result["models"][0]["label"] == "AI"
    assert result["models"][1]["label"] == "HUMAN"

    assert result["ensemble"]["models_agree"] is False

    assert result["thresholds"]["model_1"] == 0.70
    assert result["thresholds"]["model_2"] == 0.50

    assert result["warnings"] == [
        "Test models disagree."
    ]

    assert result["details"]["model_1"]["score"] == 0.82
    assert result["details"]["model_2"]["score"] == 0.31


# ---------------------------------------------------------
# Input validation
# ---------------------------------------------------------

def test_langgraph_rejects_missing_file(
    graph_agent,
    fake_agent,
    tmp_path,
):
    missing_path = str(
        tmp_path / "missing.txt"
    )

    result = graph_agent.detect(missing_path)

    assert result["status"] == "error"
    assert result["prediction"] is None
    assert result["error"]["type"] == "FileNotFoundError"

    assert fake_agent.calls == []


def test_langgraph_rejects_directory(
    graph_agent,
    fake_agent,
    tmp_path,
):
    result = graph_agent.detect(str(tmp_path))

    assert result["status"] == "error"
    assert result["prediction"] is None
    assert result["error"]["type"] == "ValueError"

    assert fake_agent.calls == []


def test_langgraph_rejects_empty_text_content(
    graph_agent,
    fake_agent,
    tmp_path,
):
    file_path = create_input_file(
        tmp_path,
        "sample.txt",
    )

    result = graph_agent.detect(
        file_path,
        text_content="   ",
    )

    assert result["status"] == "error"
    assert result["error"]["type"] == "ValueError"

    assert fake_agent.calls == []


# ---------------------------------------------------------
# Unsupported video
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "filename",
    [
        "sample.mp4",
        "sample.avi",
        "sample.mov",
        "sample.mkv",
    ],
)
def test_langgraph_rejects_video(
    graph_agent,
    fake_agent,
    tmp_path,
    filename,
):
    file_path = create_input_file(
        tmp_path,
        filename,
    )

    result = graph_agent.detect(file_path)

    assert result["status"] == "error"
    assert result["prediction"] is None

    assert fake_agent.calls == []


# ---------------------------------------------------------
# Detector error handling
# ---------------------------------------------------------

def test_langgraph_returns_standardized_detector_error(
    tmp_path,
):
    file_path = create_input_file(
        tmp_path,
        "sample.txt",
    )

    agent = LangGraphDetectionAgent(
        detector_agent=FailingDetectorAgent(),
    )

    result = agent.detect(file_path)

    assert result["status"] == "error"
    assert result["modality"] == "text"
    assert result["prediction"] is None

    assert result["error"]["type"] == "RuntimeError"
    assert result["error"]["message"] == (
        "Simulated detector failure."
    )


# ---------------------------------------------------------
# Result validation
# ---------------------------------------------------------

def test_langgraph_rejects_invalid_prediction(
    tmp_path,
):
    file_path = create_input_file(
        tmp_path,
        "sample.txt",
    )

    agent = LangGraphDetectionAgent(
        detector_agent=InvalidDetectorAgent(),
    )

    result = agent.detect(file_path)

    assert result["status"] == "error"
    assert result["prediction"] is None
    assert result["error"]["type"] == "ValueError"


# ---------------------------------------------------------
# Model readiness
# ---------------------------------------------------------

def test_model_status_does_not_initialize_detectors():
    agent = LangGraphDetectionAgent(
        detector_agent=FakeDetectorAgent(),
    )

    status = agent.get_model_status()

    assert status == {
        "text": False,
        "image": False,
        "audio": False,
    }


# ---------------------------------------------------------
# Interface compatibility
# ---------------------------------------------------------

def test_langgraph_agent_supports_raise_errors_argument(
    tmp_path,
):
    file_path = str(
        tmp_path / "missing.txt"
    )

    agent = LangGraphDetectionAgent(
        detector_agent=FakeDetectorAgent(),
    )

    # The graph's validation nodes return standardized errors.
    # The public compatibility argument is accepted.
    result = agent.detect(
        file_path,
        raise_errors=True,
    )

    assert result["status"] == "error"