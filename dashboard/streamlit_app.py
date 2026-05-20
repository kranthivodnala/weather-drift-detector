import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os
from datetime import datetime

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DRIFT_LOG = os.path.join(DATA_DIR, "drift_log.csv")
PREDICTIONS_LOG = os.path.join(DATA_DIR, "predictions_log.csv")
WEATHER_LOG = os.path.join(DATA_DIR, "weather_log.csv")
DRIFT_REPORT = os.path.join(DATA_DIR, "drift_report.html")

st.set_page_config(
    page_title="Weather Drift Detector",
    page_icon="🌤️",
    layout="wide",
)

st.title("🌤️ Weather Drift Detector")
st.caption(f"Last refreshed: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")

if st.button("Refresh"):
    st.rerun()


# ── Helper ──────────────────────────────────────────────────────────────────
def load_csv(path, label):
    if not os.path.exists(path):
        st.warning(f"{label} not found. Run the pipeline first.")
        return None
    df = pd.read_csv(path)
    if df.empty:
        st.warning(f"{label} is empty.")
        return None
    return df


# ── Section 1: Drift Status ──────────────────────────────────────────────────
st.header("Drift Status")

drift_df = load_csv(DRIFT_LOG, "Drift log")

if drift_df is not None:
    latest = drift_df.iloc[-1]
    is_drifting = str(latest.get("is_drifting", "False")).lower() == "true"

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        status = "DRIFT DETECTED" if is_drifting else "No Drift"
        color = "red" if is_drifting else "green"
        st.metric("Status", status)

    with col2:
        st.metric("KS Statistic", latest.get("primary_ks_stat", "N/A"))

    with col3:
        pval = latest.get("primary_p_value", "N/A")
        st.metric("P-Value", pval, help="Below 0.05 = drift detected")

    with col4:
        st.metric("Drifted Columns", latest.get("drifted_columns", "None"))

    if is_drifting:
        st.error("Model drift detected — predictions are diverging from the reference distribution. Consider retraining.")
    else:
        st.success("No drift detected. Model predictions are stable.")

    # Drift history chart
    st.subheader("KS Statistic Over Time")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=drift_df["checked_at"],
        y=drift_df["primary_ks_stat"],
        mode="lines+markers",
        name="KS Statistic",
        line=dict(color="#1D9E75", width=2),
    ))
    fig.add_hline(y=0.05, line_dash="dash", line_color="red", annotation_text="Drift threshold (p=0.05)")
    fig.update_layout(
        height=280,
        margin=dict(t=20, b=20, l=0, r=0),
        xaxis_title="Time (UTC)",
        yaxis_title="KS Statistic",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Section 2: Prediction vs Actual ─────────────────────────────────────────
st.header("Predictions vs Actuals")

pred_df = load_csv(PREDICTIONS_LOG, "Predictions log")

if pred_df is not None:
    recent = pred_df.tail(48)  # last 48 hours

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=recent["time"], y=recent["temperature_2m"],
        mode="lines", name="Actual temp", line=dict(color="#185FA5", width=2)
    ))
    fig2.add_trace(go.Scatter(
        x=recent["time"], y=recent["predicted_temp"],
        mode="lines", name="Predicted temp",
        line=dict(color="#D85A30", width=2, dash="dot")
    ))
    fig2.update_layout(
        height=300,
        margin=dict(t=20, b=20, l=0, r=0),
        xaxis_title="Time",
        yaxis_title="Temperature (°C)",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Prediction error distribution
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Error Distribution")
        fig3 = px.histogram(
            recent, x="prediction_error", nbins=20,
            color_discrete_sequence=["#534AB7"]
        )
        fig3.update_layout(height=250, margin=dict(t=20, b=20, l=0, r=0),
                           plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3, use_container_width=True)

    with col_b:
        st.subheader("Summary Stats")
        stats = recent["prediction_error"].describe().round(3)
        st.dataframe(stats.to_frame(name="prediction_error"), use_container_width=True)


# ── Section 3: Raw Weather Feed ──────────────────────────────────────────────
st.header("Live Weather Feed")

weather_df = load_csv(WEATHER_LOG, "Weather log")
if weather_df is not None:
    st.dataframe(
        weather_df.tail(24)[["time", "temperature_2m", "humidity", "windspeed", "apparent_temp", "fetched_at"]],
        use_container_width=True,
        height=300,
    )


# ── Section 4: Evidently Report ──────────────────────────────────────────────
if os.path.exists(DRIFT_REPORT):
    st.header("Full Evidently Drift Report")
    with open(DRIFT_REPORT, "r") as f:
        html_content = f.read()
    st.components.v1.html(html_content, height=600, scrolling=True)
