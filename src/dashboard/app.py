"""QuantaHealth Streamlit dashboard.

Two views:
    1. Pharmacist — enter two drug names, get severity + confidence
    2. Admin     — model registry, A/B comparison, drift over time

Run:
    streamlit run src/dashboard/app.py
"""
import time
import requests
import pandas as pd
import streamlit as st
import plotly.express as px

API_URL = "http://localhost:8000"

st.set_page_config(page_title="QuantaHealth", page_icon="💊", layout="wide")

st.markdown("""
<style>
.disclaimer {
    background-color: #fff3cd; color: #856404; padding: 12px;
    border-left: 4px solid #ffc107; border-radius: 4px; margin-bottom: 16px;
}
.severity-major   { color: #b71c1c; font-weight: 600; }
.severity-moderate { color: #ef6c00; font-weight: 600; }
.severity-minor   { color: #2e7d32; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# Disclaimer banner — present on every view
st.markdown(
    '<div class="disclaimer">⚠️ <b>Research prototype.</b> Not a medical device. '
    'Not clinically validated. Predictions must not be used for actual prescribing decisions.</div>',
    unsafe_allow_html=True,
)

st.title("💊 QuantaHealth")
st.caption("Hybrid quantum-classical drug interaction severity classifier")

view = st.sidebar.radio("View", ["Pharmacist", "Admin / A/B comparison"])


def call_api(drug_a: str, drug_b: str, variant: str) -> dict | None:
    try:
        resp = requests.post(
            f"{API_URL}/predict",
            json={"drug_a": drug_a, "drug_b": drug_b},
            headers={"X-Model-Variant": variant},
            timeout=30,
        )
        if resp.status_code != 200:
            st.error(f"API error ({resp.status_code}): {resp.json().get('detail', resp.text)}")
            return None
        return resp.json()
    except requests.RequestException as e:
        st.error(f"Could not reach API at {API_URL}. Is it running? ({e})")
        return None


def severity_class(severity: str) -> str:
    return f"severity-{severity.lower()}"


# ─────────────────────────── PHARMACIST VIEW ──────────────────────────────────
if view == "Pharmacist":
    st.subheader("Check a drug interaction")
    col1, col2, col3 = st.columns([3, 3, 2])
    with col1:
        drug_a = st.text_input("Drug A", value="Aspirin")
    with col2:
        drug_b = st.text_input("Drug B", value="Warfarin")
    with col3:
        variant = st.selectbox("Model variant", ["classical", "hybrid"])

    if st.button("Check interaction", type="primary", use_container_width=True):
        if not drug_a.strip() or not drug_b.strip():
            st.warning("Enter both drug names.")
        else:
            with st.spinner("Looking up drugs and running model..."):
                result = call_api(drug_a, drug_b, variant)
            if result:
                sev = result["severity"]
                conf = result["confidence"]
                st.markdown(f"### Predicted severity: <span class='{severity_class(sev)}'>{sev}</span>",
                            unsafe_allow_html=True)
                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Confidence", f"{conf:.1%}")
                col_b.metric("Model", result["model_used"])
                col_c.metric("Inference time", f"{result['inference_ms']:.0f} ms")

                st.markdown("**Probability distribution:**")
                probs_df = pd.DataFrame(
                    [{"class": k, "probability": v} for k, v in result["probabilities"].items()]
                )
                fig = px.bar(probs_df, x="class", y="probability", range_y=[0, 1])
                fig.update_layout(height=300, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

                st.info("Reminder: this is a research prototype. Always cross-check with authoritative sources before any clinical action.")


# ─────────────────────────── ADMIN VIEW ───────────────────────────────────────
else:
    st.subheader("A/B comparison: classical vs hybrid")
    st.write("Run the same drug pair through both models and compare predictions and latency.")

    col1, col2 = st.columns(2)
    with col1:
        drug_a = st.text_input("Drug A", value="Aspirin", key="admin_a")
    with col2:
        drug_b = st.text_input("Drug B", value="Warfarin", key="admin_b")

    if st.button("Compare", type="primary"):
        with st.spinner("Running both models..."):
            classical_result = call_api(drug_a, drug_b, "classical")
            hybrid_result    = call_api(drug_a, drug_b, "hybrid")

        if classical_result and hybrid_result:
            comparison = pd.DataFrame([
                {
                    "Model": "Classical",
                    "Prediction": classical_result["severity"],
                    "Confidence": f"{classical_result['confidence']:.1%}",
                    "Latency (ms)": f"{classical_result['inference_ms']:.0f}",
                },
                {
                    "Model": "Hybrid (Quantum)",
                    "Prediction": hybrid_result["severity"],
                    "Confidence": f"{hybrid_result['confidence']:.1%}",
                    "Latency (ms)": f"{hybrid_result['inference_ms']:.0f}",
                },
            ])
            st.dataframe(comparison, use_container_width=True, hide_index=True)

            agree = classical_result["severity"] == hybrid_result["severity"]
            if agree:
                st.success(f"✓ Models agree: **{classical_result['severity']}**")
            else:
                st.warning(
                    f"⚠ Models disagree: classical → **{classical_result['severity']}**, "
                    f"hybrid → **{hybrid_result['severity']}**"
                )

            # Side-by-side probability bars
            cls_probs = pd.DataFrame([
                {"class": k, "model": "classical", "probability": v}
                for k, v in classical_result["probabilities"].items()
            ])
            hyb_probs = pd.DataFrame([
                {"class": k, "model": "hybrid", "probability": v}
                for k, v in hybrid_result["probabilities"].items()
            ])
            combined = pd.concat([cls_probs, hyb_probs])
            fig = px.bar(combined, x="class", y="probability", color="model",
                         barmode="group", range_y=[0, 1])
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Model registry")
    st.write("Models registered in MLflow. Run `mlflow ui` and visit http://localhost:5000 for full details.")
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        col_a, col_b = st.columns(2)
        col_a.metric("Classical model loaded", "✓ yes" if health["classical_model_loaded"] else "✗ no")
        col_b.metric("Hybrid model loaded",    "✓ yes" if health["hybrid_model_loaded"]    else "✗ no")
    except Exception:
        st.warning("Could not reach API for health status.")