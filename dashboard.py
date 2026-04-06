import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Factory Health Monitor", layout="wide")
st.title("🏭 Factory Machine Health Monitor")

# -------------------------------
# LOAD DATA
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("machine_data_advanced.csv", parse_dates=["timestamp"])
    df = df.sort_values(["machine_id", "timestamp"])

    # Feature engineering (same as training)
    df["temp_mean_24h"] = df.groupby("machine_id")["temperature"].rolling(24).mean().reset_index(0, drop=True)
    df["temp_std_24h"] = df.groupby("machine_id")["temperature"].rolling(24).std().reset_index(0, drop=True)
    df["vib_mean_24h"] = df.groupby("machine_id")["vibration"].rolling(24).mean().reset_index(0, drop=True)
    df["pressure_mean_24h"] = df.groupby("machine_id")["pressure"].rolling(24).mean().reset_index(0, drop=True)
    df["pressure_delta_1h"] = df.groupby("machine_id")["pressure"].diff()
    df["temp_ratio"] = df["temperature"] / df["temp_mean_24h"]

    # Handle NaN
    df = df.fillna(method="bfill").fillna(method="ffill")

    return df

# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model():
    return joblib.load("failure_predictor.pkl")

df = load_data()
model = load_model()

# -------------------------------
# FEATURES
# -------------------------------
feature_cols = [
    "temperature","vibration","pressure","runtime_hours",
    "temp_mean_24h","temp_std_24h","vib_mean_24h",
    "pressure_delta_1h","temp_ratio"
]

# -------------------------------
# PREDICTIONS
# -------------------------------
df["risk_score"] = model.predict_proba(df[feature_cols])[:, 1]
df["status"] = (df["risk_score"] > 0.3).astype(int)

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.header("📊 Machine Selector")

machines = df["machine_id"].unique()
machine = st.sidebar.selectbox("Select Machine", machines)

# Filter machine data
machine_df = df[df["machine_id"] == machine].copy()
latest = machine_df.iloc[-1]

# -------------------------------
# STATUS PANEL
# -------------------------------
col1, col2, col3, col4 = st.columns(4)

with col1:
    if latest["failure_flag"] == 1:
        st.error("❌ FAILED")
    elif latest["status"] == 1:
        st.warning("⚠️ AT RISK")
    else:
        st.success("✅ HEALTHY")

with col2:
    st.metric(
        "Temperature",
        f"{latest['temperature']:.1f}°F",
        delta=f"{latest['temperature'] - latest['temp_mean_24h']:.1f} vs avg"
    )

with col3:
    st.metric("Risk Score", f"{latest['risk_score']:.2%}")

with col4:
    st.metric("Runtime", f"{int(latest['runtime_hours'])} hrs")

# -------------------------------
# THRESHOLD SLIDER
# -------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Settings")

threshold = st.sidebar.slider(
    "Risk Threshold",
    0.1, 0.9, 0.3, 0.05
)

machine_df["user_status"] = (machine_df["risk_score"] > threshold).astype(int)

if machine_df.iloc[-1]["user_status"] == 1:
    st.sidebar.warning(f"⚠️ Machine {machine} is AT RISK")
else:
    st.sidebar.success(f"✅ Machine {machine} is HEALTHY")

# -------------------------------
# CHARTS
# -------------------------------
st.subheader(f"📈 Machine {machine} Trends")

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

# Temperature
axes[0].plot(machine_df["timestamp"], machine_df["temperature"], label="Temp")
axes[0].plot(machine_df["timestamp"], machine_df["temp_mean_24h"], label="24h Avg")
axes[0].axhline(85, linestyle="--")
axes[0].set_ylabel("Temp")
axes[0].legend()

# Vibration
axes[1].plot(machine_df["timestamp"], machine_df["vibration"], label="Vibration")
axes[1].plot(machine_df["timestamp"], machine_df["vib_mean_24h"], label="24h Avg")
axes[1].axhline(0.4, linestyle="--")
axes[1].set_ylabel("Vibration")
axes[1].legend()

# Risk Score
axes[2].plot(machine_df["timestamp"], machine_df["risk_score"], label="Risk")
axes[2].axhline(threshold, linestyle="--", color="red")
axes[2].set_ylabel("Risk")
axes[2].legend()

plt.xticks(rotation=45)
plt.tight_layout()
st.pyplot(fig)

# -------------------------------
# AT RISK TABLE
# -------------------------------
st.subheader("⚠️ At-Risk Machines")

latest_data = df.groupby("machine_id").last().reset_index()
at_risk = latest_data[latest_data["risk_score"] > threshold]

if len(at_risk) > 0:
    st.dataframe(
        at_risk[["machine_id","temperature","vibration","risk_score"]]
        .sort_values("risk_score", ascending=False)
    )
else:
    st.success("No machines at risk 🎉")

# -------------------------------
# RAW DATA
# -------------------------------
with st.expander("📋 Raw Data"):
    st.dataframe(machine_df.tail(100))
