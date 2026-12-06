import pytest
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from src.feature_engineering import URLFeatureExtractor

@pytest.fixture
def tiny_model():
    urls = [
        "https://example.com", "https://wikipedia.org",
        "http://secure-login-account.example.invalid/verify",
        "http://192.0.2.1/bank/login",
        "https://python.org", "http://paypal-secure-login.invalid/update",
    ]
    y = [0, 0, 1, 1, 0, 1]
    model = Pipeline([
        ("features", URLFeatureExtractor()),
        ("classifier", LogisticRegression()),
    ])
    model.fit(pd.DataFrame({"URL": urls}), y)
    return model
