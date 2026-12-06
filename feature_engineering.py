"""URL-only lexical feature extraction and sklearn-compatible transformers."""
import ipaddress
import re
from urllib.parse import urlsplit
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SUSPICIOUS_TERMS = (
    "login", "signin", "verify", "account", "secure", "update", "password",
    "confirm", "bank", "payment", "wallet", "webscr", "support", "recover",
    "authenticate", "invoice", "gift", "free", "bonus",
)
SPECIAL_CHARS = set("!@#$%^&*()_+-=[]{};':\",.<>/?\\|`~")

def validate_url(value):
    """Validate URL syntax without resolving DNS or making a network request."""
    if not isinstance(value, str) or not value.strip():
        return False, "Enter a non-empty URL."
    value = value.strip()
    if len(value) > 4096:
        return False, "URL is too long (maximum 4096 characters)."
    if any(ord(ch) < 32 for ch in value):
        return False, "URL contains control characters."
    candidate = value if "://" in value else "http://" + value
    try:
        parsed = urlsplit(candidate)
        host = parsed.hostname
        _ = parsed.port
    except ValueError:
        return False, "Malformed URL."
    if parsed.scheme.lower() not in {"http", "https"}:
        return False, "Only HTTP and HTTPS URL strings are supported."
    if not host or "." not in host and host.lower() != "localhost":
        return False, "Enter a URL containing a valid-looking hostname."
    if " " in host:
        return False, "Hostname cannot contain spaces."
    return True, ""

def _parse(value):
    text = str(value).strip()
    candidate = text if "://" in text else "http://" + text
    try:
        parsed = urlsplit(candidate)
        host = (parsed.hostname or "").lower()
        _ = parsed.port
    except ValueError:
        parsed, host = urlsplit("http://invalid.invalid"), ""
    return text, parsed, host

def extract_url_features(value):
    """Return numeric features available from the URL string alone."""
    text, parsed, host = _parse(value)
    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0
    labels = [part for part in host.split(".") if part]
    digits = sum(ch.isdigit() for ch in text)
    letters = sum(ch.isalpha() for ch in text)
    special = sum(ch in SPECIAL_CHARS for ch in text)
    encoded = len(re.findall(r"%[0-9a-fA-F]{2}", text))
    lower = text.lower()
    features = {
        "url_length": len(text),
        "domain_length": len(host),
        "num_dots": text.count("."),
        "num_hyphens": text.count("-"),
        "num_at": text.count("@"),
        "num_digits": digits,
        "digit_ratio": digits / max(len(text), 1),
        "num_letters": letters,
        "letter_ratio": letters / max(len(text), 1),
        "num_special_chars": special,
        "special_char_ratio": special / max(len(text), 1),
        "num_subdomains": max(len(labels) - 2, 0),
        "num_query_params": parsed.query.count("&") + (1 if parsed.query else 0),
        "num_equals": text.count("="),
        "num_question_marks": text.count("?"),
        "num_ampersands": text.count("&"),
        "num_slashes": text.count("/"),
        "num_percent_encoded": encoded,
        "has_ip_address": is_ip,
        "uses_https": int(parsed.scheme.lower() == "https"),
        "has_port": int(parsed.port is not None) if parsed else 0,
        "has_double_slash_path": int("//" in parsed.path),
        "has_punycode": int("xn--" in host),
        "has_suspicious_term": int(any(term in lower for term in SUSPICIOUS_TERMS)),
    }
    for term in SUSPICIOUS_TERMS:
        features[f"term_{term}"] = int(term in lower)
    return features

class URLFeatureExtractor(BaseEstimator, TransformerMixin):
    """Transform a URL column into a dense numeric feature matrix."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        values = _get_urls(X)
        rows = [extract_url_features(v) for v in values]
        return pd.DataFrame(rows).to_numpy(dtype=np.float64)
    def get_feature_names_out(self, input_features=None):
        return np.array(list(extract_url_features("https://example.com").keys()), dtype=object)

class URLColumnSelector(BaseEstimator, TransformerMixin):
    """Select URL strings from a DataFrame or a one-dimensional input."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return np.asarray(_get_urls(X), dtype=str)
    def get_feature_names_out(self, input_features=None):
        return np.array(["URL"], dtype=object)

def _get_urls(X):
    if isinstance(X, pd.DataFrame):
        if "URL" in X.columns:
            return X["URL"].fillna("").astype(str).tolist()
        if X.shape[1] == 1:
            return X.iloc[:, 0].fillna("").astype(str).tolist()
    arr = np.asarray(X)
    if arr.ndim == 2:
        arr = arr[:, 0]
    return [str(v) for v in arr]
