"""Metrics, model selection, and evaluation visualizations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, precision_recall_curve,
    average_precision_score,
)

def evaluate_models(models, X_test, y_test, output_dir="reports"):
    out = Path(output_dir)
    figures = out / "figures"
    results_dir = out / "results"
    figures.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    results, predictions = {}, {}
    for name, model in models.items():
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        predictions[name] = (pred, prob)
        results[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "phishing_recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, prob)) if prob is not None else None,
            "average_precision": float(average_precision_score(y_test, prob)) if prob is not None else None,
            "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
        }
    # Explicit selection rule: maximize phishing recall subject to precision >= 0.70;
    # if none qualifies, maximize F1. Tie-break on ROC-AUC then precision.
    eligible = [(n, m) for n, m in results.items() if m["precision"] >= 0.70]
    pool = eligible or list(results.items())
    selected = max(pool, key=lambda item: (
        item[1]["phishing_recall"], item[1]["f1"],
        item[1]["roc_auc"] if item[1]["roc_auc"] is not None else -1,
        item[1]["precision"],
    ))[0]
    results["selected_model"] = selected
    results["selection_rule"] = (
        "Highest phishing recall among models with precision >= 0.70; "
        "if no model meets that precision floor, highest F1. Ties use ROC-AUC then precision."
    )
    with (results_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    pd.DataFrame({k: v for k, v in results.items() if isinstance(v, dict)}).T.to_csv(
        results_dir / "model_comparison.csv"
    )
    _plot_class_metrics(results, figures / "model_comparison.png")
    _plot_confusion(models[selected], X_test, y_test, figures / "confusion_matrix.png")
    _plot_curves(predictions, y_test, figures)
    return results

def _plot_class_metrics(results, path):
    names = [n for n, v in results.items() if isinstance(v, dict)]
    metrics = ["precision", "phishing_recall", "f1", "roc_auc"]
    x = np.arange(len(names))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, metric in enumerate(metrics):
        vals = [results[n][metric] or 0 for n in names]
        ax.bar(x + (i - 1.5) * width, vals, width, label=metric.replace("_", " ").title())
    ax.set_xticks(x, names, rotation=12)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model evaluation on held-out test data")
    ax.legend()
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

def _plot_confusion(model, X, y, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y, model.predict(X), labels=[0, 1],
        display_labels=["Legitimate", "Phishing"], cmap="Blues", ax=ax,
    )
    ax.set_title("Selected model confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

def _plot_curves(predictions, y, directory):
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (_, prob) in predictions.items():
        if prob is not None:
            p, r, _ = precision_recall_curve(y, prob)
            ax.plot(r, p, label=name)
    ax.set_xlabel("Phishing recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(directory / "precision_recall.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (_, prob) in predictions.items():
        if prob is not None:
            fpr, tpr, _ = roc_curve(y, prob)
            ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(directory / "roc_curve.png", dpi=160)
    plt.close(fig)


def create_data_visualizations(clean_data, output_dir="reports/figures"):
    """Create descriptive plots from the cleaned URL-only modeling table."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = clean_data.copy()
    data["url_length"] = data["URL"].astype(str).str.len()

    fig, ax = plt.subplots(figsize=(7, 4))
    counts = data["label"].value_counts().reindex([0, 1], fill_value=0)
    ax.bar(["Legitimate", "Phishing"], counts.values)
    ax.set_ylabel("Number of URLs")
    ax.set_title("Class distribution after cleaning")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "class_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for label, name in [(0, "Legitimate"), (1, "Phishing")]:
        values = data.loc[data["label"] == label, "url_length"]
        ax.hist(values.clip(upper=300), bins=45, alpha=.55, density=True, label=name)
    ax.set_xlabel("URL length (values capped at 300 for display)")
    ax.set_ylabel("Density")
    ax.set_title("URL length distribution by class")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "url_length_distribution.png", dpi=160)
    plt.close(fig)

    # Compare a compact set of directly computable lexical characteristics.
    from .feature_engineering import extract_url_features
    sample_parts = [
        group.sample(min(len(group), 5000), random_state=42)
        for _, group in data.groupby("label")
    ]
    sample = pd.concat(sample_parts, ignore_index=True)
    rows = []
    for _, row in sample.iterrows():
        features = extract_url_features(row["URL"])
        features["label"] = int(row["label"])
        rows.append(features)
    feature_frame = pd.DataFrame(rows)
    columns = ["url_length", "domain_length", "num_dots", "num_hyphens",
               "num_digits", "num_special_chars", "has_ip_address", "uses_https"]
    means = feature_frame.groupby("label")[columns].mean().T
    ax = means.rename(columns={0: "Legitimate", 1: "Phishing"}).plot(
        kind="bar", figsize=(10, 5), width=.78
    )
    ax.set_title("Mean URL characteristics by class (stratified sample)")
    ax.set_ylabel("Mean feature value")
    ax.set_xlabel("URL feature")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=.25)
    ax.legend(title="Class")
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(out / "url_characteristics_comparison.png", dpi=160)
    plt.close(fig)
