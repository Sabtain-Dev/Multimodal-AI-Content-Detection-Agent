"""Application configuration for the FastAPI backend."""

import os
from pathlib import Path

from src.agent.modality_router import (
    IMAGE_EXTENSIONS,
    AUDIO_EXTENSIONS,
)

APP_NAME = "Multimodal AI Content Detection API"
APP_VERSION = "1.0.0"

API_PREFIX = "/api/v1"

MAX_TEXT_LENGTH = int(os.getenv("MAX_TEXT_LENGTH", "100000"))
MAX_IMAGE_SIZE_MB = int(os.getenv("MAX_IMAGE_SIZE_MB", "10"))
MAX_AUDIO_SIZE_MB = int(os.getenv("MAX_AUDIO_SIZE_MB", "25"))

if MAX_TEXT_LENGTH < 1:
    raise ValueError("MAX_TEXT_LENGTH must be positive.")

if MAX_IMAGE_SIZE_MB < 1:
    raise ValueError("MAX_IMAGE_SIZE_MB must be positive.")

if MAX_AUDIO_SIZE_MB < 1:
    raise ValueError("MAX_AUDIO_SIZE_MB must be positive.")

MAX_IMAGE_SIZE_BYTES = MAX_IMAGE_SIZE_MB * 1024 * 1024
MAX_AUDIO_SIZE_BYTES = MAX_AUDIO_SIZE_MB * 1024 * 1024

UPLOAD_CHUNK_SIZE = 1024 * 1024

# The API must never accept extensions that the main
# modality router cannot process.

ALLOWED_IMAGE_TYPES = {
    ".jpg": {"image/jpeg"},
    ".jpeg": {"image/jpeg"},
    ".png": {"image/png"},
    ".webp": {"image/webp"},
}

ALLOWED_AUDIO_TYPES = {
    ".wav": {
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
    },
    ".mp3": {
        "audio/mpeg",
        "audio/mp3",
    },
    ".ogg": {
        "audio/ogg",
        "application/ogg",
    },
    ".m4a": {
        "audio/mp4",
        "audio/x-m4a",
    },
    ".flac": {
        "audio/flac",
        "audio/x-flac",
    },
}

# Fail fast if the API and modality router drift apart.
if set(ALLOWED_IMAGE_TYPES) != IMAGE_EXTENSIONS:
    raise RuntimeError(
        "API image extensions do not match modality router."
    )

if set(ALLOWED_AUDIO_TYPES) != AUDIO_EXTENSIONS:
    raise RuntimeError(
        "API audio extensions do not match modality router."
    )

_temp_directory = os.getenv("API_TEMP_DIRECTORY")
TEMP_DIRECTORY = Path(_temp_directory) if _temp_directory else None

if TEMP_DIRECTORY is not None:
    TEMP_DIRECTORY.mkdir(parents=True, exist_ok=True)

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()