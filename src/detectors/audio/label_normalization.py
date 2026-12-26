from typing import Any, Dict

MODEL_1 = "Sayantan090/audio-fake-detector"
MODEL_2 = "Mahmoud59/wav2vec2-fake-audio-detector"

MODEL_LABEL_MAPS = {
    MODEL_1: {"FAKE": "AI", "REAL": "HUMAN"},
    MODEL_2: {"LABEL_0": "AI", "LABEL_1": "HUMAN"},
}


def normalize_audio_label(model_name: str, raw_label: str) -> str:
    """Normalize a model-native label to the canonical AI/HUMAN label."""
    try:
        label_map = MODEL_LABEL_MAPS[model_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported audio model: '{model_name}'") from exc

    clean_label = str(raw_label).strip().upper()
    try:
        return label_map[clean_label]
    except KeyError as exc:
        raise ValueError(
            f"Unknown label '{raw_label}' for model '{model_name}'"
        ) from exc


def build_normalized_prediction(
    model_name: str,
    native_label: str,
    score: float,
) -> Dict[str, Any]:
    """Build a normalized prediction record for one audio model."""
    score = float(score)
    if not 0.0 <= score <= 1.0:
        raise ValueError("score must be between 0.0 and 1.0")
    return {
        "model": model_name,
        "native_label": native_label,
        "normalized_label": normalize_audio_label(model_name, native_label),
        "score": score,
    }


def compute_confidence_indicator(
    score: float,
    models_agree: bool = True,
) -> str:
    """Return a heuristic score band, capped at Moderate on disagreement.

    This is not a calibrated statistical confidence estimate.
    """
    if not 0.0 <= score <= 1.0:
        raise ValueError("Confidence score must be between 0.0 and 1.0")

    if score >= 0.90 or score <= 0.10:
        indicator = "High"
    elif score >= 0.75 or score <= 0.25:
        indicator = "Moderate"
    else:
        indicator = "Low"

    if not models_agree and indicator == "High":
        return "Moderate"
    return indicator