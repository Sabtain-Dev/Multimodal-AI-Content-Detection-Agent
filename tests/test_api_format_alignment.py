"""Tests ensuring API upload formats match the modality router."""

from fastapi.testclient import TestClient

from src.agent.modality_router import (
    IMAGE_EXTENSIONS,
    AUDIO_EXTENSIONS,
)
from src.api import config
from src.api import main


def test_api_image_extensions_match_router():
    assert set(config.ALLOWED_IMAGE_TYPES) == IMAGE_EXTENSIONS


def test_api_audio_extensions_match_router():
    assert set(config.ALLOWED_AUDIO_TYPES) == AUDIO_EXTENSIONS


def test_unsupported_image_extensions_are_not_allowed():
    assert ".bmp" not in config.ALLOWED_IMAGE_TYPES
    assert ".tif" not in config.ALLOWED_IMAGE_TYPES
    assert ".tiff" not in config.ALLOWED_IMAGE_TYPES


def test_unsupported_audio_extensions_are_not_allowed():
    assert ".aac" not in config.ALLOWED_AUDIO_TYPES
    assert ".opus" not in config.ALLOWED_AUDIO_TYPES


def test_api_rejects_bmp_upload():
    client = TestClient(main.app)

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "sample.bmp",
                b"test",
                "image/bmp",
            )
        },
    )

    assert response.status_code == 415


def test_api_rejects_tiff_upload():
    client = TestClient(main.app)

    response = client.post(
        "/api/v1/detect/image",
        files={
            "file": (
                "sample.tiff",
                b"test",
                "image/tiff",
            )
        },
    )

    assert response.status_code == 415


def test_api_rejects_aac_upload():
    client = TestClient(main.app)

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "sample.aac",
                b"test",
                "audio/aac",
            )
        },
    )

    assert response.status_code == 415


def test_api_rejects_opus_upload():
    client = TestClient(main.app)

    response = client.post(
        "/api/v1/detect/audio",
        files={
            "file": (
                "sample.opus",
                b"test",
                "audio/opus",
            )
        },
    )

    assert response.status_code == 415