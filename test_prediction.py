import pytest
from src.prediction import predict_url, load_model

def test_prediction_shape(tiny_model):
    result = predict_url(tiny_model, "https://example.com")
    assert result["label"] in (0, 1)
    assert 0.0 <= result["phishing_probability"] <= 1.0
    assert result["classification"] in ("Phishing", "Likely legitimate")

def test_malformed_input_rejected(tiny_model):
    with pytest.raises(ValueError):
        predict_url(tiny_model, "not a url")

def test_missing_model_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")
