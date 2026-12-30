"""Validate uploaded image and audio file contents.

Image validation uses Pillow to verify that the file can be
opened and that its actual format matches its extension.

Audio validation checks the container/file signature. WAV files
receive an additional structural check using Python's wave module.
"""

import wave
from pathlib import Path
from typing import Dict

from PIL import Image, UnidentifiedImageError


IMAGE_FORMATS: Dict[str, str] = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
}


def _validate_image(file_path: Path, extension: str) -> None:
    """Verify that an image is decodable and matches its extension."""

    expected_format = IMAGE_FORMATS.get(extension)

    if expected_format is None:
        raise ValueError("Unsupported image extension.")

    try:
        with Image.open(file_path) as image:
            actual_format = image.format

            if actual_format != expected_format:
                raise ValueError(
                    "Image content does not match the file extension."
                )

            # Verify the image structure without fully loading pixel data.
            image.verify()

    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        raise ValueError(
            "Uploaded image is invalid or corrupted."
        ) from exc


def _validate_wav(file_path: Path) -> None:
    """Validate the WAV container and its basic audio structure."""

    try:
        with wave.open(str(file_path), "rb") as audio_file:
            if audio_file.getnchannels() < 1:
                raise ValueError("WAV file has no audio channels.")

            if audio_file.getframerate() < 1:
                raise ValueError("WAV file has an invalid sample rate.")

            if audio_file.getnframes() < 1:
                raise ValueError("WAV file contains no audio frames.")

    except (
        wave.Error,
        EOFError,
        OSError,
    ) as exc:
        raise ValueError(
            "Uploaded WAV file is invalid or corrupted."
        ) from exc


def _validate_audio_signature(
    file_path: Path,
    extension: str,
) -> None:
    """Check the expected container or file signature for audio."""

    with file_path.open("rb") as audio_file:
        header = audio_file.read(16)

    if extension == ".wav":
        valid = (
            len(header) >= 12
            and header[0:4] == b"RIFF"
            and header[8:12] == b"WAVE"
        )

        if not valid:
            raise ValueError("File content is not a valid WAV container.")

        _validate_wav(file_path)
        return

    if extension == ".flac":
        if not header.startswith(b"fLaC"):
            raise ValueError("File content is not a FLAC stream.")
        return

    if extension == ".ogg":
        if not header.startswith(b"OggS"):
            raise ValueError("File content is not an OGG container.")
        return

    if extension == ".mp3":
        # MP3 files commonly begin with an ID3 tag or an MPEG frame sync.
        has_id3_tag = header.startswith(b"ID3")
        has_mpeg_frame = (
            len(header) >= 2
            and header[0] == 0xFF
            and (header[1] & 0xE0) == 0xE0
        )

        if not (has_id3_tag or has_mpeg_frame):
            raise ValueError("File content is not a valid MP3 stream.")
        return

    if extension == ".m4a":
        # ISO Base Media File Format: the file type box starts at byte 4.
        if len(header) < 12 or header[4:8] != b"ftyp":
            raise ValueError("File content is not a valid M4A container.")
        return

    raise ValueError("Unsupported audio extension.")


def validate_media_file(
    file_path: str,
    extension: str,
    modality: str,
) -> None:
    """Validate uploaded media based on its modality and extension.

    Raises:
        ValueError: If the file is corrupt or its content does not
                    match the declared extension.
    """

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise ValueError("Uploaded temporary file does not exist.")

    if path.stat().st_size == 0:
        raise ValueError("Uploaded file is empty.")

    normalized_extension = extension.lower()

    if modality == "image":
        _validate_image(path, normalized_extension)
        return

    if modality == "audio":
        _validate_audio_signature(path, normalized_extension)
        return

    raise ValueError("Unsupported media modality.")