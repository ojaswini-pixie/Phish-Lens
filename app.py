"""PhishLens Streamlit application. Submitted URLs are never visited."""
import json
from pathlib import Path
import streamlit as st
import pandas as pd
from src.prediction import load_model, predict_url

st.set_page_config(page_title="PhishLens | URL Intelligence", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root { --ink:#eaf0ff; --muted:#9ba9c5; }
.stApp { background: radial-gradient(circle at 10% 0%, #172c4d 0, #0b1220 42%, #080d18 100%); color:var(--ink); }
.block-container { padding-top: 2rem; max-width: 1250px; }
[data-testid="stSidebar"] { background:#0c1729; border-right:1px solid #20324e; }
.hero { padding:1.5rem 1.7rem; border:1px solid #29415f; border-radius:18px; background:linear-gradient(120deg,#142b49,#111c30); margin-bottom:1.2rem; }
.hero h1 { margin:0; font-size:2.35rem; letter-spacing:-1px; }
.hero p { color:#a9bad4; margin:.35rem 0 0; }
.metric { background:#111e32; border:1px solid #253b59; padding:1rem; border-radius:14px; }
.small-muted { color:#9ba9c5; font-size:.88rem; }
.stButton>button { background:#1d9b83; color:white; border:0; border-radius:9px; font-weight:650; }
.stTextInput input { background:#111e32; color:#eaf0ff; }
</style>
""", unsafe_allow_html=True)

def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}

@st.cache_resource
def get_model():
    return load_model()

metrics = read_json("reports/results/metrics.json")
summary = read_json("reports/results/training_summary.json")
inspection = read_json("reports/results/dataset_inspection.json")

with st.sidebar:
    st.markdown("## 🛡️ PhishLens")
    st.caption("Explainable URL threat intelligence")
    page = st.radio("Navigate", ["Dashboard", "URL Scanner", "Model Performance", "About"])
    st.divider()
    st.caption("Passive analysis only. No URL is opened or fetched.")

st.markdown('<div class="hero"><h1>🛡️ PhishLens</h1><p>Explainable AI for phishing URL detection</p></div>', unsafe_allow_html=True)

if page == "Dashboard":
    st.subheader("Security intelligence overview")
    if not metrics or not summary:
        st.warning("No trained model/report artifacts found. Run `python train.py` first.")
    else:
        selected = metrics.get("selected_model", "Not available")
        cols = st.columns(4)
        values = [
            ("Records used", f'{summary.get("dataset_rows_after_cleaning", 0):,}'),
            ("Selected model", selected),
            ("Phishing recall", f'{metrics.get(selected, {}).get("phishing_recall", 0):.1%}'),
            ("F1 score", f'{metrics.get(selected, {}).get("f1", 0):.1%}'),
        ]
        for col, (label, value) in zip(cols, values):
            with col:
                st.markdown(f'<div class="metric"><div class="small-muted">{label}</div><h3>{value}</h3></div>', unsafe_allow_html=True)
        st.write("")
        a, b = st.columns(2)
        with a:
            st.markdown("### Dataset composition")
            ph = summary.get("phishing_rows", 0)
            leg = summary.get("legitimate_rows", 0)
            if ph + leg:
                st.bar_chart(pd.DataFrame({"Records": [leg, ph]}, index=["Legitimate", "Phishing"]))
                st.caption(f"{leg:,} legitimate · {ph:,} phishing")
        with b:
            st.markdown("### Model snapshot")
            row = metrics.get(selected, {})
            st.metric("Precision", f'{row.get("precision", 0):.3f}')
            st.metric("ROC-AUC", f'{row.get("roc_auc", 0) or 0:.3f}')
            st.metric("Accuracy", f'{row.get("accuracy", 0):.3f}')
        st.info("Metrics are generated from the held-out test set by the training script, not hardcoded demo values.")

elif page == "URL Scanner":
    st.subheader("Analyze a URL")
    st.write("Paste a URL as text. PhishLens extracts lexical patterns and does not connect to the destination.")
    url = st.text_input("Website URL", placeholder="https://example.com/login")
    if st.button("Analyze URL", type="primary"):
        if not url.strip():
            st.error("Please enter a URL.")
        else:
            try:
                model = get_model()
                result = predict_url(model, url)
                st.divider()
                left, right = st.columns([1, 1])
                with left:
                    st.markdown("### Prediction")
                    if result["label"]:
                        st.error("⚠️ Phishing indicators detected")
                    else:
                        st.success("No strong phishing indicators detected")
                    st.metric("Estimated phishing probability", f'{result["phishing_probability"]:.1%}')
                    st.write(f'**Risk band:** {result["risk"]}')
                    st.caption("This probability is a model estimate, not a calibrated guarantee of real-world risk.")
                with right:
                    if result["explanation_type"] == "logistic_regression_contributions":
                        st.markdown("### Model feature contributions")
                        st.caption("Signed contributions from the fitted Logistic Regression model. Positive values push toward phishing; negative values push toward legitimate.")
                        for item in result["explanations"]:
                            direction = "↑ phishing" if item["contribution"] > 0 else "↓ phishing"
                            st.write(f'• `{item["feature"]}` · {direction} · {item["contribution"]:.4f}')
                    else:
                        st.markdown("### Descriptive URL signals")
                        st.caption("These are observable URL characteristics, not model-specific feature attributions.")
                        for item in result["explanations"]:
                            st.write(f'• `{item["feature"]}`: {item["value"]:.3f}')
                st.warning("A lower score does not prove a website is safe. Do not enter credentials or payment information based solely on this result.")
            except FileNotFoundError as exc:
                st.error(str(exc))
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Analysis failed safely: {exc}")

elif page == "Model Performance":
    st.subheader("Held-out model evaluation")
    if not metrics:
        st.warning("Evaluation results are not available. Run `python train.py`.")
    else:
        names = [n for n, v in metrics.items() if isinstance(v, dict)]
        table = pd.DataFrame({n: {k: v.get(k) for k in
            ["accuracy", "precision", "phishing_recall", "f1", "roc_auc", "average_precision"]}
            for n, v in metrics.items() if isinstance(v, dict)}).T
        st.dataframe(table.style.format("{:.3f}"), use_container_width=True)
        st.markdown(f"**Selected model:** {metrics.get('selected_model')}")
        st.caption(metrics.get("selection_rule", ""))
        for title, path in [
            ("Class distribution", "reports/figures/class_distribution.png"),
            ("URL length distribution", "reports/figures/url_length_distribution.png"),
            ("URL characteristic comparison", "reports/figures/url_characteristics_comparison.png"),
            ("Model comparison", "reports/figures/model_comparison.png"),
            ("Confusion matrix", "reports/figures/confusion_matrix.png"),
            ("Precision-recall curves", "reports/figures/precision_recall.png"),
            ("ROC curves", "reports/figures/roc_curve.png"),
        ]:
            if Path(path).exists():
                st.markdown(f"### {title}")
                st.image(path, use_container_width=True)
        selected = metrics.get("selected_model")
        cm = metrics.get(selected, {}).get("confusion_matrix")
        if cm:
            st.caption(f"Confusion matrix order: rows = actual [legitimate, phishing], columns = predicted [legitimate, phishing]. False negatives are phishing URLs classified as legitimate.")

else:
    st.subheader("About PhishLens")
    st.markdown("""
**Objective:** build a reproducible machine-learning system that estimates whether a URL exhibits patterns associated with phishing.

**Dataset:** PhiUSIIL Phishing URL (Website), UCI Machine Learning Repository, dataset 967. Labels are mapped internally to phishing=1 and legitimate=0.

**Methodology:** URL lexical features and character n-grams are evaluated with Logistic Regression, Random Forest, and calibrated Linear SVM. Model choice prioritizes phishing recall while enforcing a precision floor where possible.

**Explainability:** explanations report statistical feature contributions or descriptive URL signals. They do not establish intent or causation.

**Limitations:** URL-only signals cannot inspect page content, redirects, DNS, certificates, reputation feeds, or newly registered domains. Dataset distribution and time period may not reflect current threats. False positives and false negatives are possible.

**Responsible use:** this tool is for education and defensive awareness. It is not a browser security product, threat-intelligence service, or guarantee of safety. Never submit secrets or credentials.
""")
    st.markdown("[UCI dataset and attribution](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)")
