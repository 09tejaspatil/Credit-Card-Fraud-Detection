import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Fraud Detector", page_icon="💳", layout="wide")

@st.cache_resource
def load_artifacts():
    model = joblib.load("models/xgb_model.joblib")
    scaler = joblib.load("models/scaler.joblib")
    cols = joblib.load("models/feature_columns.joblib")
    return model, scaler, cols

model, scaler, feature_cols = load_artifacts()

def predict(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    X = df[feature_cols].copy()
    X[["Time", "Amount"]] = scaler.transform(X[["Time", "Amount"]])
    proba = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["Fraud_Probability"] = proba.round(4)
    out["Prediction"] = np.where(proba >= threshold, "FRAUD", "Normal")
    return out

# ---------- Sidebar ----------
st.sidebar.title("⚙️ Settings")
threshold = st.sidebar.slider("Fraud threshold", 0.05, 0.95, 0.50, 0.05)
st.sidebar.caption(
    "Lower = catch more fraud (more false alarms). "
    "Higher = fewer false alarms (may miss fraud)."
)

# ---------- Header ----------
st.title("💳 Credit Card Fraud Detection")
st.caption("XGBoost + SMOTE model trained on anonymized transaction data")

tab1, tab2, tab3 = st.tabs([
    "📂 Batch Prediction",
    "🧪 Single Transaction",
    "📊 Model Performance",
])

# ---------- Tab 1: Upload CSV ----------
with tab1:
    st.subheader("Upload a CSV of transactions")
    st.write(
        "The file needs columns: Time, V1 to V28, Amount. "
        "An optional Class column is ignored."
    )
    file = st.file_uploader("Choose CSV", type="csv")
    if file:
        data = pd.read_csv(file)
        missing = [c for c in feature_cols if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            result = predict(data, threshold)
            n_fraud = int((result["Prediction"] == "FRAUD").sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Transactions", f"{len(result):,}")
            c2.metric("Flagged as Fraud", f"{n_fraud:,}")
            c3.metric("Fraud Rate", f"{100 * n_fraud / len(result):.2f}%")

            fig = px.histogram(
                result,
                x="Fraud_Probability",
                nbins=50,
                title="Distribution of Fraud Probability",
                log_y=True,
            )
            st.plotly_chart(fig, use_container_width=True)

            st.write("**Flagged transactions**")
            flagged = result[result["Prediction"] == "FRAUD"]
            st.dataframe(
                flagged.sort_values("Fraud_Probability", ascending=False),
                use_container_width=True,
            )

            st.download_button(
                "⬇️ Download all results",
                result.to_csv(index=False).encode(),
                "fraud_predictions.csv",
                "text/csv",
            )

# ---------- Tab 2: Single transaction ----------
with tab2:
    st.subheader("Test one transaction")
    st.write(
        "Enter Time and Amount; V1 to V28 default to 0 (an average transaction). "
        "Try a few extreme values to see the model react."
    )
    a, b = st.columns(2)
    time_val = a.number_input("Time (seconds)", value=50000.0)
    amount = b.number_input("Amount", value=100.0, min_value=0.0)

    with st.expander("Advanced: set V1 to V28"):
        vcols = st.columns(4)
        v_vals = {}
        for i in range(1, 29):
            v_vals[f"V{i}"] = vcols[(i - 1) % 4].number_input(
                f"V{i}", value=0.0, key=f"v{i}"
            )

    if st.button("🔍 Check transaction", type="primary"):
        row = pd.DataFrame([{"Time": time_val, **v_vals, "Amount": amount}])
        res = predict(row, threshold).iloc[0]
        p = res["Fraud_Probability"]
        if res["Prediction"] == "FRAUD":
            st.error(f"🚨 FRAUD suspected (probability {p:.2%})")
        else:
            st.success(f"✅ Looks normal (fraud probability {p:.2%})")
        st.progress(float(p))

# ---------- Tab 3: Performance ----------
with tab3:
    st.subheader("Evaluation charts from training")
    c1, c2 = st.columns(2)
    c1.image("outputs/confusion_matrix.png", caption="Confusion Matrix")
    c2.image("outputs/pr_curve.png", caption="Precision-Recall Curve")
    st.image(
        "outputs/feature_importance.png",
        caption="Top Feature Importances",
    )

