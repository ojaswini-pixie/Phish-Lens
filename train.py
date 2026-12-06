"""Train, compare, evaluate, and serialize PhishLens models."""
import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from src.data_loader import load_uci_dataset, inspect_dataset
from src.preprocessing import prepare_dataset
from src.model_training import train_candidates, save_model, RANDOM_STATE
from src.evaluation import evaluate_models, create_data_visualizations

def main():
    parser = argparse.ArgumentParser(description="Train PhishLens models.")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--sample-size", type=int, default=None,
                        help="Optional stratified sample for quick experiments; default uses all cleaned data.")
    args = parser.parse_args()
    raw = load_uci_dataset(force_download=args.force_download)
    Path("reports/results").mkdir(parents=True, exist_ok=True)
    inspection = inspect_dataset(raw)
    with open("reports/results/dataset_inspection.json", "w", encoding="utf-8") as f:
        json.dump(inspection, f, indent=2)
    clean = prepare_dataset(raw)
    if args.sample_size:
        if args.sample_size < 100 or args.sample_size > len(clean):
            raise ValueError("--sample-size must be between 100 and the cleaned row count.")
        clean, _ = train_test_split(
            clean, train_size=args.sample_size, stratify=clean["label"],
            random_state=RANDOM_STATE,
        )
    clean.to_csv("data/processed_phishlens.csv", index=False)
    create_data_visualizations(clean)
    X = clean[["URL"]]
    y = clean["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=RANDOM_STATE
    )
    models = train_candidates(X_train, y_train)
    metrics = evaluate_models(models, X_test, y_test)
    selected_name = metrics["selected_model"]
    save_model(models[selected_name])
    summary = {
        "dataset_rows_after_cleaning": int(len(clean)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "phishing_rows": int(y.sum()),
        "legitimate_rows": int((y == 0).sum()),
        "selected_model": selected_name,
        "random_state": RANDOM_STATE,
    }
    with open("reports/results/training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("Training completed. Model saved to models/phishlens_model.joblib")

if __name__ == "__main__":
    main()
