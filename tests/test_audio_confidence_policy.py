from src.detectors.audio.label_normalization import compute_confidence_indicator

def test_high_score_is_capped_when_models_disagree():
    assert compute_confidence_indicator(0.99, models_agree=False) == "Moderate"

def test_high_score_remains_high_when_models_agree():
    assert compute_confidence_indicator(0.99, models_agree=True) == "High"

def test_low_score_is_not_artificially_increased_on_disagreement():
    assert compute_confidence_indicator(0.50, models_agree=False) == "Low"

def test_confidence_rejects_out_of_range_score():
    try:
        compute_confidence_indicator(1.1)
    except ValueError as exc:
        assert "between 0.0 and 1.0" in str(exc)
    else:
        raise AssertionError("Out-of-range score was accepted")