"""Integration tests for the FastAPI detection endpoints."""

import io
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import main


class FakeDetectionService:
    """Mock detection service matching the production service interface."""

    def detect(self, file_path, text_content=None):
        path = Path(file_path)

        assert path.exists()

        extension = path.suffix.lower()

        modality = {
            ".txt": "text",
            ".jpg": "image",
            ".jpeg": "image",
            ".png": "image",
            ".webp": "image",
            ".wav": "audio",
            ".mp3": "audio",
            ".ogg": "audio",
            ".m4a": "audio",
            ".flac": "audio",
        }.get(extension)

        assert modality is not None

        return {
            "schema_version": "1.0",
            "status": "success",
            "modality": modality,
            "input": {
                "file_name": path.name,
                "file_extension": extension,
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
            "timing": {},
        }

    def get_model_status(self):
        """Return predictable model initialization states."""

        return {
            "text": False,
            "image": False,
            "audio": False,
        }


@pytest.fixture
def client(monkeypatch, tmp_path):
    """Create an isolated FastAPI test client."""

    fake_service = FakeDetectionService()

    # The actual API uses this dependency to obtain its service.
    monkeypatch.setattr(
        main,
        "get_detection_service",
        lambda: fake_service,
    )

    # Keep temporary uploads inside pytest's temporary directory.
    monkeypatch.setattr(
        main,
        "TEMP_DIRECTORY",
        tmp_path,
    )

    with TestClient(main.app) as test_client:
        yield test_client


# ---------------------------------------------------------
# Test media builders
# ---------------------------------------------------------

def make_png():
    """Create a valid PNG image in memory."""

    buffer = io.BytesIO()

    image = Image.new(
        "RGB",
        (10, 10),
        color="red",
    )

    image.save(
        buffer,
        format="PNG",
    )

    buffer.seek(0)

    return buffer


def make_jpeg():
    """Create a valid JPEG image in memory."""

    buffer = io.BytesIO()

    image = Image.new(
        "RGB",
        (10, 10),
        color="blue",
    )

    image.save(
        buffer,
        format="JPEG",
    )

    buffer.seek(0)

    return buffer


def make_wav():
    """Create a valid WAV audio file in memory."""

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 160)

    buffer.seek(0)

    return buffer


# ---------------------------------------------------------
# Health and readiness tests
# ---------------------------------------------------------

def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert "application" in data
    assert "version" in data


def test_readiness_endpoint(client):

    response = client.get("/ready")

    assert response.status_code == 200

    data = response.json()

    assert data["ready"] is True
    assert data["status"] == "ready"

    assert "text" in data["models"]
    assert "image" in data["models"]
    assert "audio" in data["models"]


# ---------------------------------------------------------
# Text detection tests
# ---------------------------------------------------------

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


def test_text_detection_empty_input(client):

    response = client.post(
        "/api/v1/detect/text",
        json={
            "text": ""
        },
    )

    assert response.status_code == 422

    assert response.json()["status"] == "error"


def test_text_detection_missing_field(client):

    response = client.post(
        "/api/v1/detect/text",
        json={},
    )

    assert response.status_code == 422


def test_text_detection_too_long(client, monkeypatch):
    """Verify the endpoint's configured text-length limit."""

    monkeypatch.setattr(
        main,
        "MAX_TEXT_LENGTH",
        5,
    )

    response = client.post(
        "/api/v1/detect/text",
        json={
            "text": "123456"
        },
    )

    assert response.status_code == 413


# ---------------------------------------------------------
# Image detection tests
# ---------------------------------------------------------

def test_image_detection_valid_png(client):

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "sample.png",
                make_png(),
                "image/png",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["modality"] == "image"
    assert data["prediction"]["label"] == "HUMAN"


def test_image_detection_valid_jpeg(client):

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "sample.jpg",
                make_jpeg(),
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 200

    assert response.json()["modality"] == "image"


def test_image_detection_rejects_corrupt_image(client):

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "corrupt.png",
                b"this is not an image",
                "image/png",
            )
        },
    )

    assert response.status_code == 415


def test_image_detection_rejects_extension_content_mismatch(client):

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "sample.png",
                make_jpeg(),
                "image/png",
            )
        },
    )

    assert response.status_code == 415


def test_image_detection_rejects_unsupported_extension(client):

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "sample.gif",
                b"GIF89a",
                "image/gif",
            )
        },
    )

    assert response.status_code == 415


def test_image_detection_rejects_mime_mismatch(client):

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "sample.png",
                make_png(),
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 415


# ---------------------------------------------------------
# Audio detection tests
# ---------------------------------------------------------

def test_audio_detection_valid_wav(client):

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "sample.wav",
                make_wav(),
                "audio/wav",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["modality"] == "audio"
    assert data["prediction"]["label"] == "HUMAN"


def test_audio_detection_rejects_corrupt_wav(client):

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "corrupt.wav",
                b"this is not a WAV file",
                "audio/wav",
            )
        },
    )

    assert response.status_code == 415


def test_audio_detection_rejects_image_content(client):

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "sample.wav",
                make_png(),
                "audio/wav",
            )
        },
    )

    assert response.status_code == 415


def test_audio_detection_rejects_unsupported_extension(client):

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "sample.aac",
                b"audio data",
                "audio/aac",
            )
        },
    )

    assert response.status_code == 415


def test_audio_detection_rejects_mime_mismatch(client):

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "sample.wav",
                make_wav(),
                "audio/mpeg",
            )
        },
    )

    assert response.status_code == 415


# ---------------------------------------------------------
# Empty upload tests
# ---------------------------------------------------------

def test_image_upload_empty_file_rejected(client):

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "empty.png",
                b"",
                "image/png",
            )
        },
    )

    assert response.status_code == 400


def test_audio_upload_empty_file_rejected(client):

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "empty.wav",
                b"",
                "audio/wav",
            )
        },
    )

    assert response.status_code == 400


# ---------------------------------------------------------
# Temporary-file cleanup tests
# ---------------------------------------------------------

def test_image_temp_file_removed_after_success(client, tmp_path):

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "sample.png",
                make_png(),
                "image/png",
            )
        },
    )

    assert response.status_code == 200

    assert list(tmp_path.iterdir()) == []


def test_audio_temp_file_removed_after_success(client, tmp_path):

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "sample.wav",
                make_wav(),
                "audio/wav",
            )
        },
    )

    assert response.status_code == 200

    assert list(tmp_path.iterdir()) == []


def test_temp_file_removed_after_invalid_image(client, tmp_path):

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "invalid.png",
                b"invalid image data",
                "image/png",
            )
        },
    )

    assert response.status_code == 415

    assert list(tmp_path.iterdir()) == []


def test_temp_file_removed_after_invalid_audio(client, tmp_path):

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "invalid.wav",
                b"invalid audio data",
                "audio/wav",
            )
        },
    )

    assert response.status_code == 415

    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------
# Upload-size limit tests
# ---------------------------------------------------------

def test_image_upload_size_limit(client, monkeypatch):

    monkeypatch.setattr(
        main,
        "MAX_IMAGE_SIZE_BYTES",
        10,
    )

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "large.png",
                b"x" * 100,
                "image/png",
            )
        },
    )

    assert response.status_code == 413


def test_audio_upload_size_limit(client, monkeypatch):

    monkeypatch.setattr(
        main,
        "MAX_AUDIO_SIZE_BYTES",
        10,
    )

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "large.wav",
                b"x" * 100,
                "audio/wav",
            )
        },
    )

    assert response.status_code == 413