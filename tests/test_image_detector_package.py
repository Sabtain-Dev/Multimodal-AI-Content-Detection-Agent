import pytest

from src.detectors.image import ImageDetector, evaluate_image_ensemble


def test_image_detector_public_api_imports(tmp_path):
    image_path = tmp_path / "test.jpg"
    image_path.write_bytes(b"test image")

    detector = ImageDetector()
    result = detector.predict(str(image_path), 0.8, 0.2)

    assert result["modality"] == "image"
    assert result["label"] == "HUMAN"
    assert result["model_2"]["label"] == "HUMAN"


def test_ensemble_uses_valid_optional_defaults():
    result = evaluate_image_ensemble(0.80, 0.20, None, None)
    assert result["label"] == "HUMAN"
    assert result["decision_mode"] == "model_2_primary_fallback"


def test_image_detector_runs_both_models(tmp_path, monkeypatch):
    image_path = tmp_path / "test.png"
    image_path.write_bytes(b"test image")
    detector = ImageDetector()

    def load_classifier(model_name):
        label = "ai" if "Ateeqq" in model_name else "artificial"
        return lambda _path, top_k=None: [{"label": label, "score": 0.8}]

    monkeypatch.setattr(detector, "_load_classifier", load_classifier)
    result = detector.predict(str(image_path))

    assert result["model_1"]["score"] == pytest.approx(0.8)
    assert result["model_2"]["score"] == pytest.approx(0.8)
    assert result["label"] == "AI"


def test_image_detector_uses_configured_thresholds(tmp_path):
    image_path = tmp_path / "test.png"
    image_path.write_bytes(b"test image")

    result = ImageDetector(m1_threshold=0.90).predict(
        str(image_path),
        m1_score=0.80,
        m2_score=0.80,
    )

    assert result["model_1"]["label"] == "HUMAN"
    assert result["model_2"]["label"] == "AI"
    assert result["label"] == "AI"


def test_image_detector_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        ImageDetector().predict(str(tmp_path / "missing.png"))
