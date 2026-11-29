
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Vault | Fraud Intelligence",
    page_icon="💳",
    layout="wide"
)

# ==================================================
# MODEL AND FEATURES
# ==================================================

MODEL_PATH = Path("random_forest_model.pkl")

FEATURES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, None

    artifact = joblib.load(MODEL_PATH)

    if isinstance(artifact, dict):
        return artifact["model"], artifact["threshold"]

    return artifact, 0.5


model, threshold = load_model()

# ==================================================
# DESIGN
# ==================================================

st.html("""
<style>

.stApp {
    background:
        radial-gradient(ellipse at 8% 0%, #174b3b 0%, transparent 35%),
        radial-gradient(ellipse at 90% 15%, #243c35 0%, transparent 30%),
        #101b19;
    color: #f0f5ef;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stAppViewContainer"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

h1, h2, h3, h4, p, label {
    color: inherit;
}

p, label {
    color: #d0ddd4;
}

@keyframes rise {
    from {
        opacity: 0;
        transform: translateY(24px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes glow {
    0%, 100% {
        box-shadow: 0 0 18px rgba(103, 210, 154, 0.12);
    }
    50% {
        box-shadow: 0 0 35px rgba(103, 210, 154, 0.3);
    }
}

@keyframes float {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-9px); }
}

.hero, .panel, .stat-card {
    animation: rise 0.8s ease both;
}

.hero {
    background: linear-gradient(120deg, #1c4437, #19372f 60%, #263c32);
    border: 1px solid rgba(177, 220, 190, 0.2);
    border-radius: 28px;
    padding: 38px;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: clamp(34px, 5vw, 55px);
    color: #f2f6ed;
    font-weight: 750;
    letter-spacing: -2px;
    line-height: 1.12;
}

.hero p {
    color: #c4d8c9;
    font-size: 16px;
    line-height: 1.8;
}

.eyebrow {
    color: #b9e2b9 !important;
    text-transform: uppercase;
    letter-spacing: 3px;
    font-size: 11px;
    font-weight: 700;
}

.credit-card {
    background: linear-gradient(135deg, #c4dda9, #78b68b 55%, #245a48);
    color: #10251d;
    border-radius: 22px;
    padding: 25px;
    min-height: 210px;
    max-width: 350px;
    margin: 15px auto;
    box-shadow: 0 18px 45px rgba(0,0,0,0.3);
    animation: float 5s ease-in-out infinite, glow 4s ease-in-out infinite;
    transition: transform 0.3s ease;
}

.credit-card:hover {
    transform: rotate(-2deg) scale(1.035);
}

.credit-card * {
    color: #10251d !important;
}

.card-top {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1px;
}

.chip {
    width: 42px;
    height: 31px;
    border-radius: 7px;
    background: #e0e5b9;
    border: 1px solid rgba(16,37,29,0.3);
    margin-top: 24px;
}

.card-number {
    font-size: 18px;
    letter-spacing: 3px;
    margin-top: 22px;
    font-weight: 750;
}

.card-bottom {
    display: flex;
    justify-content: space-between;
    font-size: 10px;
    margin-top: 15px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.panel {
    background: rgba(31, 52, 44, 0.92);
    border: 1px solid rgba(176, 211, 183, 0.2);
    border-radius: 22px;
    padding: 27px;
    margin-top: 20px;
    margin-bottom: 18px;
    transition: all 0.3s ease;
}

.panel:hover {
    transform: translateY(-4px);
    border-color: #8fc99a;
    box-shadow: 0 12px 30px rgba(0,0,0,0.2);
}

.panel-title {
    font-size: 23px;
    font-weight: 750;
    color: #eff6ee !important;
    margin-bottom: 7px;
}

.muted {
    color: #b9cdbd !important;
    font-size: 14px;
}

/* UPLOAD AREA */

[data-testid="stFileUploader"] {
    background: linear-gradient(135deg, #355d46, #294b3a) !important;
    border: 2px solid #a8d7a3 !important;
    border-radius: 22px !important;
    padding: 22px !important;
    box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    animation: rise 0.9s ease both;
    transition: all 0.3s ease !important;
}

[data-testid="stFileUploader"]:hover {
    border-color: #e1f4c8 !important;
    transform: translateY(-5px);
    box-shadow: 0 12px 35px rgba(135, 215, 145, 0.22);
}

[data-testid="stFileUploaderDropzone"] {
    background: #e0f0d9 !important;
    border: 2px dashed #39724d !important;
    border-radius: 16px !important;
    transition: all 0.3s ease !important;
}

[data-testid="stFileUploaderDropzone"]:hover {
    background: #cce8c4 !important;
    transform: scale(1.012);
}

[data-testid="stFileUploaderDropzone"] * {
    color: #183b29 !important;
    font-weight: 650 !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #20583c !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    transition: all 0.25s ease !important;
}

[data-testid="stFileUploaderDropzone"] button:hover {
    background: #123e2a !important;
    transform: scale(1.06);
}

/* BUTTONS */

.stButton button,
.stDownloadButton button {
    background: linear-gradient(110deg, #8ecb9e, #c0dfa9) !important;
    color: #10251d !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 12px 24px !important;
    font-weight: 750 !important;
    transition: all 0.25s ease !important;
}

.stButton button:hover,
.stDownloadButton button:hover {
    transform: translateY(-4px) scale(1.02);
    box-shadow: 0 9px 25px rgba(142, 203, 158, 0.3);
}

.stButton button:active,
.stDownloadButton button:active {
    transform: scale(0.96);
}

/* RESULT CARDS */

.stat-card {
    background: linear-gradient(135deg, #28483a, #203a30);
    border: 1px solid rgba(190,220,195,0.16);
    border-radius: 18px;
    padding: 21px;
    min-height: 112px;
    transition: all 0.3s ease;
}

.stat-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 12px 28px rgba(0,0,0,0.25);
    border-color: #9bd6a6;
}

.stat-label {
    color: #b9cdbd !important;
    font-size: 12px;
    letter-spacing: 1px;
}

.stat-value {
    color: #f0f5ef !important;
    font-size: 29px;
    font-weight: 750;
    margin-top: 9px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #527461;
    border-radius: 12px;
}

[data-testid="stExpander"] {
    background: #1c332b;
    border: 1px solid #527461;
    border-radius: 12px;
    transition: all 0.3s ease;
}

[data-testid="stExpander"]:hover {
    border-color: #a8dcae;
}

hr {
    border-color: rgba(190,220,195,0.15);
}

</style>
""")

# ==================================================
# HERO SECTION
# ==================================================

left, right = st.columns([1.4, 1])

with left:
    st.html("""
    <div class="hero">
        <div class="eyebrow">
            FINANCIAL SECURITY • INTELLIGENCE
        </div>

        <h1>
            Every transaction<br>
            has a story.
        </h1>

        <p>
            A smarter way to examine transaction activity.
            Upload your transaction dataset and let machine
            learning identify potentially suspicious patterns.
        </p>

        <div style="margin-top:22px;color:#b9e2b9;font-size:12px;letter-spacing:1.5px;">
            ◉ FRAUD DETECTION / TRANSACTION ANALYSIS
        </div>
    </div>
    """)

with right:
    st.html("""
    <div style="padding:15px 5px;">
        <div class="credit-card">
            <div class="card-top">
                <span>VAULT BANK</span>
                <span>◉ ◉</span>
            </div>

            <div class="chip"></div>

            <div class="card-number">
                •••• &nbsp; •••• &nbsp; •••• &nbsp; 2048
            </div>

            <div class="card-bottom">
                <span>SECURE ACCOUNT</span>
                <span>VISA</span>
            </div>
        </div>
    </div>
    """)

# ==================================================
# BULK CSV ANALYSIS
# ==================================================

st.html("""
<div class="panel">
    <div class="eyebrow">TRANSACTION INTELLIGENCE</div>

    <div class="panel-title">
        Bulk CSV Analysis
    </div>

    <div class="muted">
        Bring your transaction data. Let our model examine
        patterns and flag potentially fraudulent activity.
    </div>

    <div style="margin-top:16px;color:#b9e2b9;font-size:13px;letter-spacing:1px;">
        ✦ MULTIPLE TRANSACTIONS • AUTOMATED ANALYSIS
    </div>
</div>
""")

uploaded_file = st.file_uploader(
    "Drop your transaction CSV here or browse files",
    type=["csv"],
    help="Upload a CSV containing the 30 numerical features used by this model."
)

# ==================================================
# FILE PROCESSING
# ==================================================

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        if data.empty:
            st.warning("The uploaded CSV contains no transactions.")

        else:
            st.success(
                f"File uploaded successfully: {len(data):,} transactions found."
            )

            missing_features = [
                feature for feature in FEATURES
                if feature not in data.columns
            ]

            if missing_features:
                st.error(
                    "Your dataset is missing required features: "
                    + ", ".join(missing_features)
                )

            elif model is None:
                st.error(
                    "Model file not found. Keep random_forest_model.pkl "
                    "in the same folder as app.py."
                )

            else:
                with st.expander("Preview uploaded transactions"):
                    st.dataframe(
                        data.head(10),
                        use_container_width=True
                    )

                if st.button(
                    "Analyse Transactions",
                    use_container_width=True
                ):

                    X = data[FEATURES].apply(
                        pd.to_numeric,
                        errors="coerce"
                    )

                    if X.isnull().any().any():
                        st.error(
                            "Some feature values are missing or non-numerical. "
                            "Please clean your CSV and upload again."
                        )

                    else:
                        with st.spinner("Examining transaction patterns..."):

                            probabilities = model.predict_proba(X)[:, 1]

                            predictions = (
                                probabilities >= threshold
                            ).astype(int)

                            results = data.copy()

                            results["Fraud_Probability"] = (
                                probabilities * 100
                            ).round(2)

                            results["Prediction"] = [
                                "Fraudulent" if p == 1 else "Legitimate"
                                for p in predictions
                            ]

                            fraud_count = int(
                                (predictions == 1).sum()
                            )

                            legitimate_count = (
                                len(predictions) - fraud_count
                            )

                            st.session_state["analysis_results"] = results
                            st.session_state["fraud_count"] = fraud_count
                            st.session_state["legitimate_count"] = legitimate_count
                            st.session_state["predictions"] = predictions
                            st.session_state["original_data"] = data

    except Exception as e:
        st.error(f"Unable to process this file: {e}")

# ==================================================
# ANALYSIS RESULTS
# ==================================================

if "analysis_results" in st.session_state:

    results = st.session_state["analysis_results"]
    fraud_count = st.session_state["fraud_count"]
    legitimate_count = st.session_state["legitimate_count"]
    predictions = st.session_state["predictions"]
    original_data = st.session_state["original_data"]

    st.markdown("---")
    st.markdown("## Your analysis")

    total = len(results)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.html(f"""
        <div class="stat-card">
            <div class="stat-label">TRANSACTIONS ANALYSED</div>
            <div class="stat-value">{total:,}</div>
        </div>
        """)

    with c2:
        st.html(f"""
        <div class="stat-card">
            <div class="stat-label">POTENTIAL FRAUDS</div>
            <div class="stat-value" style="color:#ff9b86;">{fraud_count:,}</div>
        </div>
        """)

    with c3:
        st.html(f"""
        <div class="stat-card">
            <div class="stat-label">LEGITIMATE TRANSACTIONS</div>
            <div class="stat-value" style="color:#a9d8b5;">{legitimate_count:,}</div>
        </div>
        """)

    st.markdown("### Transaction results")

    fraud_only = results[
        results["Prediction"] == "Fraudulent"
    ]

    if not fraud_only.empty:
        st.warning(
            f"{fraud_count} transaction(s) were flagged for further review."
        )

        st.dataframe(
            fraud_only,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.success("No transactions were flagged by the model.")

    with st.expander("View all analysed transactions"):
        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

    csv_data = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Analysis Report",
        data=csv_data,
        file_name="fraud_detection_results.csv",
        mime="text/csv",
        use_container_width=True
    )

    # ----------------------------------------------
    # MODEL EVALUATION
    # ----------------------------------------------

    if "Class" in original_data.columns:

        st.markdown("---")
        st.markdown("### Model evaluation")

        actual = pd.to_numeric(
            original_data["Class"],
            errors="coerce"
        )

        if actual.isna().any() or not actual.isin([0, 1]).all():
            st.warning(
                "The Class column contains invalid labels. "
                "Evaluation cannot be calculated."
            )

        else:
            actual = actual.astype(int)

            precision = precision_score(
                actual,
                predictions,
                zero_division=0
            )

            recall = recall_score(
                actual,
                predictions,
                zero_division=0
            )

            f1 = f1_score(
                actual,
                predictions,
                zero_division=0
            )

            e1, e2, e3 = st.columns(3)

            e1.metric("Precision", f"{precision:.2%}")
            e2.metric("Recall", f"{recall:.2%}")
            e3.metric("F1 Score", f"{f1:.2f}")

            matrix = confusion_matrix(
                actual,
                predictions,
                labels=[0, 1]
            )

            st.write("Confusion matrix")

            st.dataframe(
                pd.DataFrame(
                    matrix,
                    index=["Actual Legitimate", "Actual Fraud"],
                    columns=["Predicted Legitimate", "Predicted Fraud"]
                ),
                use_container_width=True
            )

# ==================================================
# FOOTER
# ==================================================

st.html("""
<hr>

<div style="text-align:center;padding:25px;color:#a9beb0;">

    <div style="
        font-size:20px;
        font-weight:800;
        color:#c5ddca;
        letter-spacing:3px;
    ">
        VAULT
    </div>

    <div style="font-size:11px;letter-spacing:2px;margin-top:8px;">
        SMARTER TRANSACTIONS. SAFER DECISIONS.
    </div>

    <div style="font-size:11px;margin-top:14px;">
        Academic machine learning project • Predictions require human review
    </div>

</div>
""")
