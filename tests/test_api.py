"""Tests for the FastAPI backend."""

from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from src.api import main


class FakeDetectionService:
    """Mock detection service for API tests."""

    def detect(
        self,
        file_path,
        text_content=None,
    ):

        path = Path(file_path)

        assert path.exists()

        modality = {
            ".txt": "text",
            ".png": "image",
            ".jpg": "image",
            ".wav": "audio",
        }.get(path.suffix.lower())

        return {
            "schema_version": "1.0",
            "status": "success",
            "modality": modality,
            "input": {
                "file_name": path.name,
                "file_extension": path.suffix,
                "mime_type": None,
            },
            "prediction": {
                "label": "HUMAN",
                "score": 0.85,
                "ai_score": 0.15,
                "score_semantics": "test_score",
            },
            "confidence": {
                "indicator": None,
                "basis": "test",
            },
            "models": [],
            "ensemble": {},
            "thresholds": {},
            "warnings": [],
            "limitations": [],
            "error": None,
            "label": "HUMAN",
            "score": 0.85,
        }

    def get_model_status(self):

        return {
            "text": False,
            "image": False,
            "audio": False,
        }


@pytest.fixture
def client(monkeypatch, tmp_path):

    monkeypatch.setattr(
        main,
        "get_detection_service",
        lambda: FakeDetectionService(),
    )

    monkeypatch.setattr(
        main,
        "TEMP_DIRECTORY",
        str(tmp_path),
    )

    with TestClient(main.app) as test_client:

        yield test_client


# ------------------------------------------------
# Health tests
# ------------------------------------------------

def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"


def test_ready_endpoint(client):

    response = client.get("/ready")

    assert response.status_code == 200

    data = response.json()

    assert data["ready"] is True

    assert "text" in data["models"]
    assert "image" in data["models"]
    assert "audio" in data["models"]


# ------------------------------------------------
# Text endpoint tests
# ------------------------------------------------

def test_text_detection_success(client):

    response = client.post(
        "/api/v1/detect/text",
        json={
            "text": "Artificial intelligence is useful."
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["modality"] == "text"
    assert data["prediction"]["label"] == "HUMAN"


def test_text_empty_input(client):

    response = client.post(
        "/api/v1/detect/text",
        json={
            "text": ""
        },
    )

    assert response.status_code == 422

    assert response.json()["status"] == "error"


def test_text_whitespace_input(client):

    response = client.post(
        "/api/v1/detect/text",
        json={
            "text": "     "
        },
    )

    assert response.status_code == 422


def test_text_missing_field(client):

    response = client.post(
        "/api/v1/detect/text",
        json={},
    )

    assert response.status_code == 422


# ------------------------------------------------
# Image endpoint tests
# ------------------------------------------------

def test_image_detection_success(client):

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "sample.png",
                b"fake-image-content",
                "image/png",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["modality"] == "image"


def test_image_invalid_extension(client):

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "sample.exe",
                b"content",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 415


def test_image_mime_mismatch(client):

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "sample.png",
                b"content",
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 415


# ------------------------------------------------
# Audio endpoint tests
# ------------------------------------------------

def test_audio_detection_success(client):

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "sample.wav",
                b"fake-audio-content",
                "audio/wav",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["modality"] == "audio"


def test_audio_invalid_extension(client):

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "sample.exe",
                b"content",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 415


def test_audio_mime_mismatch(client):

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "sample.wav",
                b"content",
                "audio/mpeg",
            )
        },
    )

    assert response.status_code == 415


# ------------------------------------------------
# File-size tests
# ------------------------------------------------

def test_image_file_size_limit(client, monkeypatch):

    monkeypatch.setattr(
        main,
        "MAX_IMAGE_SIZE_BYTES",
        5,
    )

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "large.png",
                b"123456789",
                "image/png",
            )
        },
    )

    assert response.status_code == 413


def test_audio_file_size_limit(client, monkeypatch):

    monkeypatch.setattr(
        main,
        "MAX_AUDIO_SIZE_BYTES",
        5,
    )

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "large.wav",
                b"123456789",
                "audio/wav",
            )
        },
    )

    assert response.status_code == 413


# ------------------------------------------------
# Temporary-file cleanup
# ------------------------------------------------

def test_image_temporary_file_cleanup(client, tmp_path):

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "sample.png",
                b"image-data",
                "image/png",
            )
        },
    )

    assert response.status_code == 200

    remaining_files = list(tmp_path.iterdir())

    assert remaining_files == []


def test_audio_temporary_file_cleanup(client, tmp_path):

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "sample.wav",
                b"audio-data",
                "audio/wav",
            )
        },
    )

    assert response.status_code == 200

    remaining_files = list(tmp_path.iterdir())

    assert remaining_files == []