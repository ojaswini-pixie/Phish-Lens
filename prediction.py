"""Safe URL-only prediction and statistical explanation utilities."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .feature_engineering import validate_url, extract_url_features

def load_model(path="models/phishlens_model.joblib"):
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(
            "Trained model not found. Run `python train.py` before launching the app."
        )
    return joblib.load(model_path)

def explain_prediction(model, url, top_n=6):
    """
    Explain LR feature contributions when available. For other models, return
    the largest URL lexical signals as descriptive inputs, not causal claims.
    """
    contributions = []
    explanation_type = "descriptive_url_signals"
    try:
        features = model.named_steps["features"]
        classifier = model.named_steps["classifier"]
        transformed = features.transform(pd.DataFrame({"URL": [url]}))
        if hasattr(classifier, "coef_"):
            weights = classifier.coef_[0]
            names = features.get_feature_names_out()
            row = transformed.toarray()[0] if hasattr(transformed, "toarray") else np.asarray(transformed)[0]
            values = row * weights
            indices = np.argsort(np.abs(values))[-top_n:][::-1]
            contributions = [
                {"feature": str(names[i]), "contribution": float(values[i])}
                for i in indices if abs(values[i]) > 1e-9
            ]
            if contributions:
                explanation_type = "logistic_regression_contributions"
    except Exception:
        contributions = []
    if not contributions:
        raw = extract_url_features(url)
        selected = sorted(raw.items(), key=lambda item: abs(float(item[1])), reverse=True)[:top_n]
        contributions = [{"feature": k, "value": float(v)} for k, v in selected]
    return {"items": contributions, "type": explanation_type}

def predict_url(model, url):
    valid, error = validate_url(url)
    if not valid:
        raise ValueError(error)
    normalized = url.strip()
    candidate = normalized if "://" in normalized else "http://" + normalized
    probability = float(model.predict_proba(pd.DataFrame({"URL": [candidate]}))[0][1])
    label = int(probability >= 0.5)
    explanation = explain_prediction(model, candidate)
    return {
        "label": label,
        "classification": "Phishing" if label == 1 else "Likely legitimate",
        "phishing_probability": probability,
        "risk": "High" if probability >= 0.75 else "Medium" if probability >= 0.40 else "Lower",
        "explanations": explanation["items"],
        "explanation_type": explanation["type"],
        "normalized_url": candidate,
    }
