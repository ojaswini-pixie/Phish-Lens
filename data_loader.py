"""Download and inspect the official UCI PhiUSIIL dataset."""
from pathlib import Path
import pandas as pd

UCI_DATASET_ID = 967
UCI_URL = "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset"

def load_uci_dataset(cache_path="data/raw/phiusiil.csv", force_download=False):
    """Fetch via ucimlrepo, cache the original table, and return it."""
    cache = Path(cache_path)
    if cache.exists() and not force_download:
        return pd.read_csv(cache, low_memory=False)
    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=UCI_DATASET_ID)
        frame = dataset.data.original.copy()
    except Exception as exc:
        raise RuntimeError(
            "Could not fetch UCI dataset 967. Check internet access and run "
            "`pip install ucimlrepo`, then retry."
        ) from exc
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache, index=False)
    return frame

def inspect_dataset(frame):
    """Return compact, serializable inspection metadata."""
    return {
        "rows": int(len(frame)),
        "columns": list(map(str, frame.columns)),
        "missing_by_column": {str(k): int(v) for k, v in frame.isna().sum().items()},
        "duplicate_rows": int(frame.duplicated().sum()),
        "label_counts_original": {
            str(k): int(v) for k, v in frame["label"].value_counts(dropna=False).items()
        } if "label" in frame else {},
    }
