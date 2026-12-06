# PhishLens: Explainable AI for Phishing URL Detection

PhishLens is an educational cybersecurity and machine-learning project that estimates whether a submitted URL exhibits patterns associated with phishing. It combines URL lexical features and character-level TF-IDF, compares three classifiers, reports held-out evaluation metrics, and provides a Streamlit interface with lightweight statistical explanations.

> **Safety:** submitted URLs are parsed as strings only. The application does not open URLs, resolve DNS, fetch page content, or follow redirects. A low phishing score is not proof that a website is safe.

## Problem statement

Phishing URLs often use misleading hostnames, unusual character patterns, credential-related words, IP addresses, and obfuscation. A URL-only classifier can learn statistical associations from these signals, but cannot inspect page behavior or establish malicious intent.

## Dataset and attribution

- **Dataset:** PhiUSIIL Phishing URL (Website), UCI Machine Learning Repository, ID 967.
- **Authors:** Arvind Prasad and Shalini Chandra (2024).
- **Repository:** https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- **Citation:** Prasad, A. & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)*. UCI Machine Learning Repository. https://doi.org/10.1016/j.cose.2023.103545
- **License:** dataset CC BY 4.0. Attribute the dataset authors and UCI when redistributing derived materials.

UCI documents 235,795 records: 134,850 legitimate and 100,945 phishing. Original labels are `1 = legitimate` and `0 = phishing`. The project maps these to `1 = phishing` and `0 = legitimate` internally.

**Feature scope:** the source dataset includes both URL and webpage-derived attributes. PhishLens intentionally retains only `URL` and `label` and computes its own URL-string features. It excludes webpage source-code, title, redirect, DOM, and other unavailable-at-inference fields to avoid training-serving leakage.

## Technology stack

Python, Pandas, NumPy, Matplotlib, scikit-learn, Joblib, Streamlit, ucimlrepo, Pytest.

## Architecture

```text
UCI dataset -> inspect -> clean URL/label -> stratified split
                                      |
                    +-----------------+----------------+
                    |                 |                |
              Logistic Reg.     Random Forest     Calibrated
              lexical + char    lexical only      Linear SVM
              TF-IDF                              lexical + char
                    |                 |                |
                    +----------- evaluation ----------+
                                      |
                           select by documented rule
                                      |
                           Joblib model artifact
                                      |
                         Streamlit URL-only scanner
```

## Project layout

```text
PhishLens/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── evaluation.py
│   └── prediction.py
├── tests/
├── data/raw/
├── models/
├── reports/figures/
├── reports/results/
└── notebooks/
```

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/YOUR_USERNAME/PhishLens.git
cd PhishLens
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Download and train

The first training run downloads dataset 967 through `ucimlrepo` and caches the original CSV in `data/raw/`.

```bash
python train.py
```

Optional quick experiment using a stratified subset:

```bash
python train.py --sample-size 20000
```

Force a fresh UCI download:

```bash
python train.py --force-download
```

The default training command uses all cleaned records. It may take several minutes or longer depending on CPU and memory. The calibrated SVM is computationally demanding.

Training creates:
- `models/phishlens_model.joblib`
- `data/processed_phishlens.csv`
- `reports/results/dataset_inspection.json`
- `reports/results/training_summary.json`
- `reports/results/metrics.json`
- `reports/results/model_comparison.csv`
- `reports/figures/*.png` (class distribution, URL length, URL characteristics, model comparison, confusion matrix, PR and ROC curves)

These generated artifacts are ignored by Git by default. Run training locally before launching the dashboard.

## Launch the application

```bash
streamlit run app.py
```

The app provides:
- **Dashboard:** dataset counts and selected model metrics.
- **URL Scanner:** classification, phishing probability estimate, risk band, and explanation signals.
- **Model Performance:** metric comparison, confusion matrix, precision-recall and ROC curves.
- **About:** dataset attribution, methodology, limitations, and responsible-use notes.

## Methodology

### URL-only features

The feature extractor computes URL length, hostname length, dots, hyphens, digits, letter and special-character ratios, subdomain count, query parameter count, encoded characters, IP-literal indicator, HTTPS scheme indicator, port indicator, punycode indicator, and selected suspicious-term flags.

A character-level TF-IDF vectorizer learns 3–5 character n-grams from URL strings. It can learn recurring lexical patterns without opening the destination.

### Models

1. Logistic Regression: lexical features plus character n-grams.
2. Random Forest: lexical features only, limiting sparse high-dimensional tree training cost.
3. Calibrated Linear SVM: lexical features plus character n-grams, with sigmoid calibration for probability estimates.

The Random Forest uses a different feature representation, which is disclosed rather than pretending all models have identical inputs.

### Cleaning and leakage controls

- Required columns are checked.
- Missing URL/label rows and invalid URL strings are removed.
- Only documented labels 0 and 1 are accepted.
- Duplicate URL strings are removed.
- URLs with conflicting labels are excluded.
- `FILENAME` and all precomputed webpage-derived fields are excluded.
- A stratified, fixed-seed train/test split is used.
- Vectorizers and scalers are fitted inside model pipelines on training data only.

### Model selection

The selection rule is fixed before inspecting results: maximize phishing recall among models with precision of at least 0.70. If none meets that precision floor, maximize F1. Ties are resolved using ROC-AUC and then precision. This is a project trade-off, not a universal security threshold.

### Explainability

For Logistic Regression, the application attempts to show the largest signed input contributions using the fitted model's coefficients. For other model types, it shows descriptive lexical signals. These are statistical associations, not causal explanations of malicious behavior. Character n-gram contributions may be less intuitive than human-readable lexical features.

## Evaluation results

No performance numbers are included in this repository before the training script has actually run. After training, see `reports/results/metrics.json` and `reports/results/model_comparison.csv`. Report accuracy, precision, phishing recall, F1, ROC-AUC, and the confusion matrix from the held-out test set.

Accuracy alone is insufficient: a model can appear accurate while missing a meaningful fraction of phishing URLs. False negatives are especially important because a phishing URL predicted as legitimate may create a false sense of safety. Precision also matters because excessive false alarms make a detector less useful.

## Tests

```bash
pytest -q
```

Tests cover URL validation, feature extraction, prediction output, malformed input, and missing model artifacts.

## Screenshots

After launching the app, capture screenshots of the Dashboard, URL Scanner, and Model Performance pages and add them here. Screenshots are intentionally not fabricated.

## Limitations

- URL strings alone cannot establish whether a site is malicious.
- No DNS, WHOIS, certificate, reputation, page-content, redirect, or browser telemetry is used.
- Dataset collection time and distribution may differ from current phishing campaigns.
- Random splitting does not provide a temporal or domain-disjoint generalization test.
- Similar or templated URLs may remain correlated across train and test even after exact duplicate removal.
- Probability estimates are model-dependent and may be miscalibrated under distribution shift.
- URL lexical features can be evaded and can generate false positives.

## Future enhancements

Temporal and domain-grouped evaluation, external validation on a newer dataset, threshold tuning on a validation set, calibration diagnostics, SHAP/permutation explanations, monitoring for drift, and optional safe reputation-feed integration.

## License

The project source code is MIT licensed. The UCI PhiUSIIL dataset has its own CC BY 4.0 license and attribution requirements. These licenses are separate.
