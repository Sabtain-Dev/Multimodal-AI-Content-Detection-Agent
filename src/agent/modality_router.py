from pathlib import Path

TEXT_EXTENSIONS = {".txt", ".md", ".csv"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".m4a", ".flac"}


def detect_modality(file_path: str) -> str:
    """Return the modality for an existing supported file.

    Video remains intentionally unsupported by the main agent.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if not path.is_file():
        raise ValueError(f"Input path is not a file: {file_path}")

    extension = path.suffix.lower()
    if extension in TEXT_EXTENSIONS:
        return "text"
    if extension in IMAGE_EXTENSIONS:
        return "image"
    if extension in AUDIO_EXTENSIONS:
        return "audio"

    raise ValueError(
        f"Unsupported modality for extension '{extension}'. "
        "Currently supported: text, image, audio."
    )