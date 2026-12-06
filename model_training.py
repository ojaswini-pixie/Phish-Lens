"""Model pipelines and reproducible training orchestration."""
from pathlib import Path
import joblib
import numpy as np
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from .feature_engineering import URLFeatureExtractor, URLColumnSelector

RANDOM_STATE = 42

def build_feature_pipeline():
    return FeatureUnion([
        ("lexical", Pipeline([
            ("extract", URLFeatureExtractor()),
            ("scale", StandardScaler(with_mean=False)),
        ])),
        ("char_tfidf", Pipeline([
            ("select", URLColumnSelector()),
            ("tfidf", TfidfVectorizer(
                analyzer="char", ngram_range=(3, 5), min_df=2,
                max_features=15000, sublinear_tf=True, lowercase=True,
                dtype=np.float32,
            )),
        ])),
    ])

def build_models():
    """Return three candidates. RF uses lexical features to control memory use."""
    lr = Pipeline([
        ("features", build_feature_pipeline()),
        ("classifier", LogisticRegression(
            max_iter=1200, class_weight="balanced", solver="liblinear",
            random_state=RANDOM_STATE,
        )),
    ])
    rf = Pipeline([
        ("features", URLFeatureExtractor()),
        ("classifier", RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2, class_weight="balanced",
            n_jobs=-1, random_state=RANDOM_STATE,
        )),
    ])
    svm = Pipeline([
        ("features", build_feature_pipeline()),
        ("classifier", CalibratedClassifierCV(
            estimator=LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
            method="sigmoid", cv=3,
        )),
    ])
    return {"Logistic Regression": lr, "Random Forest": rf, "Linear SVM": svm}

def train_candidates(X_train, y_train):
    fitted = {}
    for name, model in build_models().items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        fitted[name] = model
    return fitted

def save_model(model, path="models/phishlens_model.joblib"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
