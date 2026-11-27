# app.py — Streamlit Deployment App: Predictive Maintenance
# Name: Prince Kumar Jha
#
# Required files in same folder:
#   best_model.pkl, scaler.pkl, feature_cols.pkl
#
# Run: streamlit run app.py

import streamlit as st
import numpy as np
import pandas as pd
import joblib

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="🔧",
    layout="wide",
)

# ── Load saved model artifacts ────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading trained model…")
def load_artifacts():
    model       = joblib.load('best_model.pkl')
    scaler      = joblib.load('scaler.pkl')
    feat_cols   = joblib.load('feature_cols.pkl')
    return model, scaler, feat_cols

try:
    model, scaler, feat_cols = load_artifacts()
    model_name = type(model).__name__
except FileNotFoundError as e:
    st.error(f"❌ Model file not found: {e}\n\nRun the Jupyter notebook first to generate best_model.pkl, scaler.pkl, and feature_cols.pkl.")
    st.stop()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🔧 Predictive Maintenance — Machine Failure Predictor")
st.markdown("**Prince Kumar Jha** | IIT Roorkee — Data Science Programme | Capstone Project")
st.markdown(f"Model in use: **{model_name}** | Input your machine's sensor readings below.")
st.divider()

# ── Sidebar — instructions ────────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
**Dataset:** Predictive Maintenance (10,000 records)

**Target:** Predict whether a machine will **fail** (1) or **not** (0)

**Features used:**
- Machine Type (L / M / H)
- Air Temperature [K]
- Process Temperature [K]
- Rotational Speed [rpm]
- Torque [Nm]
- Tool Wear [min]
- Derived: Power, Temp Diff, Wear Rate

**Imbalance handling:** SMOTE oversampling

**Evaluation metric:** F1 Score (best for imbalanced data)
""")

# ── Input form ────────────────────────────────────────────────────────────────
st.subheader("⚙️ Enter Machine Sensor Readings")

col1, col2, col3 = st.columns(3)

with col1:
    machine_type   = st.selectbox("Machine Type", ["L — Low", "M — Medium", "H — High"])
    type_enc       = {"L — Low": 0, "M — Medium": 1, "H — High": 2}[machine_type]

    air_temp       = st.number_input("Air Temperature [K]",
                                      min_value=290.0, max_value=310.0,
                                      value=298.0, step=0.1, format="%.1f")

    process_temp   = st.number_input("Process Temperature [K]",
                                      min_value=300.0, max_value=320.0,
                                      value=308.0, step=0.1, format="%.1f")

with col2:
    rot_speed      = st.number_input("Rotational Speed [rpm]",
                                      min_value=1000, max_value=3000,
                                      value=1500, step=10)

    torque         = st.number_input("Torque [Nm]",
                                      min_value=1.0, max_value=100.0,
                                      value=40.0, step=0.5, format="%.1f")

    tool_wear      = st.number_input("Tool Wear [min]",
                                      min_value=0, max_value=300,
                                      value=100, step=1)

with col3:
    # Derived features shown as info
    power_w    = torque * rot_speed * (2 * 3.14159 / 60)
    temp_diff  = process_temp - air_temp
    wear_rate  = tool_wear * torque

    st.markdown("**📐 Derived Features (auto-computed)**")
    st.metric("Power [W]",      f"{power_w:.2f}")
    st.metric("Temp Diff [K]",  f"{temp_diff:.2f}")
    st.metric("Wear Rate",      f"{wear_rate:.2f}")

st.divider()
predict_btn = st.button("🔍 Predict Machine Status", type="primary", use_container_width=True)

# ── Prediction ────────────────────────────────────────────────────────────────
if predict_btn:
    # Build feature vector — must match training order
    raw_features = {
        'Type'                        : type_enc,
        'Air temperature [K]'         : air_temp,
        'Process temperature [K]'     : process_temp,
        'Rotational speed [rpm]'      : rot_speed,
        'Torque [Nm]'                 : torque,
        'Tool wear [min]'             : tool_wear,
        'Power [W]'                   : power_w,
        'Temp_diff [K]'               : temp_diff,
        'Wear_rate'                   : wear_rate,
    }

    # Align to trained feature column order
    X_input = np.array([[raw_features.get(col, 0) for col in feat_cols]])
    X_scaled = scaler.transform(X_input)

    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0] if hasattr(model, 'predict_proba') else None

    st.subheader("📊 Prediction Result")

    res1, res2, res3 = st.columns(3)

    if prediction == 1:
        res1.error("⚠️ **MACHINE FAILURE PREDICTED**")
        status_color = "🔴"
        status_text  = "HIGH RISK — Schedule maintenance immediately"
    else:
        res1.success("✅ **NO FAILURE PREDICTED**")
        status_color = "🟢"
        status_text  = "LOW RISK — Machine operating normally"

    if probability is not None:
        failure_prob = probability[1] * 100
        no_fail_prob = probability[0] * 100
        res2.metric("Failure Probability",    f"{failure_prob:.2f}%")
        res3.metric("No Failure Probability", f"{no_fail_prob:.2f}%")
        st.progress(int(min(failure_prob, 100)))

    st.info(f"{status_color} **Status:** {status_text}")

    # Input summary table
    st.markdown("**📋 Input Summary:**")
    summary_df = pd.DataFrame({
        "Parameter": ["Machine Type", "Air Temp [K]", "Process Temp [K]",
                      "Rot. Speed [rpm]", "Torque [Nm]", "Tool Wear [min]",
                      "Power [W]", "Temp Diff [K]", "Wear Rate"],
        "Value":     [machine_type, air_temp, process_temp,
                      rot_speed, torque, tool_wear,
                      round(power_w,2), round(temp_diff,2), round(wear_rate,2)]
    })
    st.table(summary_df)

    # Maintenance recommendation
    st.markdown("### 🛠️ Maintenance Recommendation")
    if prediction == 1:
        st.error("""
**Immediate Action Required:**
- Stop machine operation and conduct a full inspection
- Replace tool (wear level indicates high degradation risk)
- Check lubrication and cooling systems
- Verify rotational speed and torque calibration
        """)
    else:
        if tool_wear > 200:
            st.warning("⚠️ Tool wear is high (> 200 min). Plan preventive maintenance soon.")
        elif torque > 70:
            st.warning("⚠️ Torque is elevated. Monitor for signs of overload.")
        else:
            st.success("Machine is operating within normal parameters. Continue regular monitoring schedule.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Predictive Maintenance Capstone Project · Prince Kumar Jha · IIT Roorkee Data Science")
