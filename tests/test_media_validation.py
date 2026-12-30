"""Unit tests for API image and audio content validation."""

import wave

import pytest
from PIL import Image

from src.api.media_validation import validate_media_file


@pytest.fixture
def valid_png(tmp_path):
    path = tmp_path / "valid.png"
    image = Image.new("RGB", (10, 10), color="red")
    image.save(path, format="PNG")
    return path


@pytest.fixture
def valid_jpeg(tmp_path):
    path = tmp_path / "valid.jpg"
    image = Image.new("RGB", (10, 10), color="blue")
    image.save(path, format="JPEG")
    return path


@pytest.fixture
def valid_wav(tmp_path):
    path = tmp_path / "valid.wav"

    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 160)

    return path


def test_valid_png_is_accepted(valid_png):
    validate_media_file(valid_png, ".png", "image")


def test_valid_jpeg_is_accepted(valid_jpeg):
    validate_media_file(valid_jpeg, ".jpg", "image")


def test_valid_wav_is_accepted(valid_wav):
    validate_media_file(valid_wav, ".wav", "audio")


def test_corrupt_png_is_rejected(tmp_path):
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"this is not a PNG image")

    with pytest.raises(ValueError):
        validate_media_file(path, ".png", "image")


def test_corrupt_jpeg_is_rejected(tmp_path):
    path = tmp_path / "corrupt.jpg"
    path.write_bytes(b"this is not a JPEG image")

    with pytest.raises(ValueError):
        validate_media_file(path, ".jpg", "image")


def test_jpeg_with_png_extension_is_rejected(valid_jpeg):
    with pytest.raises(ValueError):
        validate_media_file(valid_jpeg, ".png", "image")


def test_png_with_jpeg_extension_is_rejected(valid_png):
    with pytest.raises(ValueError):
        validate_media_file(valid_png, ".jpg", "image")


def test_corrupt_wav_is_rejected(tmp_path):
    path = tmp_path / "corrupt.wav"
    path.write_bytes(b"not a valid WAV file")

    with pytest.raises(ValueError):
        validate_media_file(path, ".wav", "audio")


def test_empty_wav_is_rejected(tmp_path):
    path = tmp_path / "empty.wav"

    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"")

    with pytest.raises(ValueError):
        validate_media_file(path, ".wav", "audio")


def test_png_cannot_be_validated_as_audio(valid_png):
    with pytest.raises(ValueError):
        validate_media_file(valid_png, ".wav", "audio")


def test_wav_cannot_be_validated_as_image(valid_wav):
    with pytest.raises(ValueError):
        validate_media_file(valid_wav, ".png", "image")


def test_missing_file_is_rejected(tmp_path):
    path = tmp_path / "missing.png"

    with pytest.raises(ValueError):
        validate_media_file(path, ".png", "image")


def test_empty_image_is_rejected(tmp_path):
    path = tmp_path / "empty.png"
    path.write_bytes(b"")

    with pytest.raises(ValueError):
        validate_media_file(path, ".png", "image")


def test_unsupported_modality_is_rejected(valid_png):
    with pytest.raises(ValueError):
        validate_media_file(valid_png, ".png", "video")