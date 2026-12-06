"""Dataset cleaning and target normalization."""
import pandas as pd
from urllib.parse import urlsplit

def looks_like_url(value):
    if not isinstance(value, str) or not value.strip():
        return False
    candidate = value.strip()
    try:
        parsed = urlsplit(candidate if "://" in candidate else "//" + candidate)
        return bool(parsed.netloc and "." in parsed.netloc)
    except ValueError:
        return False

def prepare_dataset(frame):
    """
    Keep only URL and label. UCI labels: 1=legitimate, 0=phishing.
    Internal target: 1=phishing, 0=legitimate.
    Conflicting duplicate URLs are removed rather than arbitrarily labeled.
    """
    required = {"URL", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    data = frame[["URL", "label"]].copy()
    data["URL"] = data["URL"].astype("string").str.strip()
    data["label"] = pd.to_numeric(data["label"], errors="coerce")
    data = data.dropna(subset=["URL", "label"])
    data = data[data["label"].isin([0, 1])]
    data = data[data["URL"].map(looks_like_url)]
    data["label"] = data["label"].astype(int).map({0: 1, 1: 0})
    data["URL"] = data["URL"].astype(str)
    conflicts = data.groupby("URL")["label"].nunique()
    conflicting_urls = set(conflicts[conflicts > 1].index)
    if conflicting_urls:
        data = data[~data["URL"].isin(conflicting_urls)]
    data = data.drop_duplicates(subset=["URL"], keep="first").reset_index(drop=True)
    if data.empty or data["label"].nunique() != 2:
        raise ValueError("Cleaning produced insufficient data or only one class.")
    return data[["URL", "label"]]
