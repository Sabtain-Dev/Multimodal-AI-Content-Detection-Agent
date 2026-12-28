"""Application configuration."""

import os


APP_NAME = "Multimodal AI Content Detection API"
APP_VERSION = "1.0.0"

API_PREFIX = "/api/v1"

MAX_TEXT_LENGTH = int(
    os.getenv("MAX_TEXT_LENGTH", "100000")
)

MAX_IMAGE_SIZE_MB = int(
    os.getenv("MAX_IMAGE_SIZE_MB", "10")
)

MAX_AUDIO_SIZE_MB = int(
    os.getenv("MAX_AUDIO_SIZE_MB", "25")
)

MAX_IMAGE_SIZE_BYTES = MAX_IMAGE_SIZE_MB * 1024 * 1024
MAX_AUDIO_SIZE_BYTES = MAX_AUDIO_SIZE_MB * 1024 * 1024

UPLOAD_CHUNK_SIZE = 1024 * 1024

ALLOWED_IMAGE_TYPES = {
    ".jpg": {"image/jpeg"},
    ".jpeg": {"image/jpeg"},
    ".png": {"image/png"},
    ".webp": {"image/webp"},
    ".bmp": {"image/bmp"},
    ".tif": {"image/tiff"},
    ".tiff": {"image/tiff"},
}

ALLOWED_AUDIO_TYPES = {
    ".wav": {"audio/wav", "audio/x-wav", "audio/wave"},
    ".mp3": {"audio/mpeg", "audio/mp3"},
    ".flac": {"audio/flac", "audio/x-flac"},
    ".ogg": {"audio/ogg", "application/ogg"},
    ".m4a": {"audio/mp4", "audio/x-m4a"},
    ".aac": {"audio/aac"},
    ".opus": {"audio/opus"},
}

TEMP_DIRECTORY = os.getenv(
    "API_TEMP_DIRECTORY",
    None,
)

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()