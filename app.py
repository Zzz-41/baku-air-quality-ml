from datetime import datetime, timedelta, timezone
import streamlit as st
import pandas as pd
import numpy as np
import requests
from xgboost import XGBRegressor
import plotly.express as px
import folium
from streamlit_folium import st_folium
import shap
import matplotlib.pyplot as plt

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Baku Smart City AQI",
                   page_icon="🌬️", layout="wide")

st.title("🌬️ Smart City Baku: AI Air Quality Forecast")
st.markdown("""
**Decision Support System (DSS)** powered by Physics-Informed XGBoost. 
Analyzes real-time meteorology and gas emissions to forecast PM2.5 concentrations 24 hours ahead with Explainable AI.
""")

FEATURE_COLUMNS = [
    "pm10", "pm2_5", "co", "no2", "so2", "o3",
    "temperature", "humidity", "pressure", "wind_speed", "rain",
    "hour", "month", "hour_sin", "hour_cos",
    "pm2_5_lag1", "pm2_5_lag24",
    "pm2_5_ewma_12h", "pm2_5_ewma_24h",
    "wind_direction_sin", "wind_direction_cos"
]

# ==========================================
# 2. LOAD MODEL & LIVE API FUNCTIONS
# ==========================================


@st.cache_resource
def load_model():
    model = XGBRegressor()
    model.load_model("xgboost_baku.json")
    return model


model = load_model()


@st.cache_data(ttl=1800)  # Cache for 30 minutes
def get_live_data():
    lat, lon = 40.4093, 49.8671

    air_url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={lat}&longitude={lon}"
        f"&hourly=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone"
        f"&past_days=2&forecast_days=1&timezone=Asia%2FBaku"
    )
    weather_url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        f"&hourly=temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m,wind_direction_10m,precipitation"
        f"&past_days=2&forecast_days=1&timezone=Asia%2FBaku"
    )

    air_resp = requests.get(air_url, timeout=10)
    air_resp.raise_for_status()
    air_df = pd.DataFrame(air_resp.json()["hourly"])
    air_df.columns = ["datetime", "pm10", "pm2_5", "co", "no2", "so2", "o3"]

    weather_resp = requests.get(weather_url, timeout=10)
    weather_resp.raise_for_status()
    weather_df = pd.DataFrame(weather_resp.json()["hourly"])
    weather_df.columns = ["datetime", "temperature", "humidity",
                          "pressure", "wind_speed", "wind_direction", "rain"]

    df = pd.merge(air_df, weather_df, on="datetime")
    df["datetime"] = pd.to_datetime(df["datetime"])

    # Filter strictly up to the current hour in Baku (UTC+4) so we don't read future API forecast rows
    now_baku = (datetime.now(timezone.utc) +
                timedelta(hours=4)).replace(tzinfo=None)
    df = df[df["datetime"] <= now_baku].sort_values("datetime")
    df = df.ffill().bfill()
    return df


def preprocess_features(df):
    df = df.copy()
    df["hour"] = df["datetime"].dt.hour
    df["month"] = df["datetime"].dt.month
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df["pm2_5_lag1"] = df["pm2_5"].shift(1)
    df["pm2_5_lag24"] = df["pm2_5"].shift(24)
    df["pm2_5_ewma_12h"] = df["pm2_5"].ewm(span=12, adjust=False).mean()
    df["pm2_5_ewma_24h"] = df["pm2_5"].ewm(span=24, adjust=False).mean()

    df["wind_direction_sin"] = np.sin(np.deg2rad(df["wind_direction"]))
    df["wind_direction_cos"] = np.cos(np.deg2rad(df["wind_direction"]))

    return df.dropna().reset_index(drop=True)


# ==========================================
# 3. DATA FETCHING & INFERENCE
# ==========================================
try:
    raw_data = get_live_data()
except Exception as e:
    st.error(
        f"Unable to fetch live meteorological data from Open-Meteo API. Please refresh in a moment. ({e})")
    st.stop()

processed_data = preprocess_features(raw_data)
latest_row = processed_data.iloc[-1:]

current_pm25 = float(latest_row["pm2_5"].values[0])
current_time = latest_row["datetime"].dt.strftime("%d %b, %H:00").values[0]

# Enforce exact column order matching training
X_predict = latest_row[FEATURE_COLUMNS]
predicted_pm25 = float(model.predict(X_predict)[0])


def get_aqi_status(val):
    if val <= 12.0:
        return "Good", "green", "Air quality is satisfactory and poses little or no risk."
    elif val <= 35.4:
        return "Moderate", "orange", "Sensitive individuals should consider limiting prolonged outdoor exertion."
    else:
        return "Hazardous (WHO)", "red", "Health alert: everyone may experience adverse effects. Limit outdoor activity."


curr_status, curr_color, _ = get_aqi_status(current_pm25)
pred_status, pred_color, pred_advice = get_aqi_status(predicted_pm25)

# ==========================================
# 4. MAIN DASHBOARD (Metrics, Map & Chart)
# ==========================================
st.markdown("---")

col_metric1, col_metric2 = st.columns(2)
with col_metric1:
    st.metric(f"Current PM2.5 ({current_time} Baku)",
              f"{current_pm25:.1f} µg/m³", curr_status)
with col_metric2:
    delta = predicted_pm25 - current_pm25
    st.metric("24-Hour AI Forecast", f"{predicted_pm25:.1f} µg/m³",
              f"{delta:+.1f} ({pred_status})", delta_color="inverse")

if pred_color == "green":
    st.success(f"**Health Advisory (Tomorrow):** {pred_advice}")
elif pred_color == "orange":
    st.warning(f"**Health Advisory (Tomorrow):** {pred_advice}")
else:
    st.error(f"**Health Advisory (Tomorrow):** {pred_advice}")

col_map, col_chart = st.columns([1, 2])

with col_map:
    st.markdown("**📍 Live Air Quality Map**")
    m = folium.Map(location=[40.4093, 49.8671], zoom_start=11,
                   tiles="OpenStreetMap", zoom_control=False)

    folium.CircleMarker(
        location=[40.4093, 49.8671],
        radius=45,
        color=curr_color,
        fill=True,
        fill_color=curr_color,
        fill_opacity=0.3,
        tooltip=f"Baku City Area<br>PM2.5: {current_pm25:.1f} µg/m³ ({curr_status})"
    ).add_to(m)

    st_folium(m, width=350, height=300, returned_objects=[])

with col_chart:
    st.markdown("**📈 24-Hour Trend & Forecast**")
    plot_df = processed_data.tail(24)[["datetime", "pm2_5"]].copy()
    plot_df["Type"] = "Historical"

    future_time = plot_df["datetime"].iloc[-1] + pd.Timedelta(hours=24)
    future_df = pd.DataFrame({"datetime": [future_time], "pm2_5": [
                             predicted_pm25], "Type": ["AI Forecast"]})

    fig = px.line(
        pd.concat([plot_df, future_df]),
        x="datetime", y="pm2_5", color="Type", markers=True, height=300,
        color_discrete_map={"Historical": "#3b82f6", "AI Forecast": "#ef4444"}
    )
    fig.add_hline(y=35.4, line_dash="dash", line_color="red",
                  annotation_text="WHO Limit (35.4)")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0),
                      xaxis_title="", yaxis_title="PM2.5 (µg/m³)")
    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 5. EXPLAINABLE AI (SHAP) & SIMULATOR
# ==========================================
st.markdown("---")
st.subheader("🔬 Scientific Analysis & Simulation")

tab1, tab2 = st.tabs(
    ["🧠 Explainable AI (SHAP)", "🎛️ City Council Simulator (What-If)"])

with tab1:
    st.markdown(
        "**Explainable AI:** How each meteorological and chemical factor influences tomorrow's forecast.")

    explainer = shap.TreeExplainer(model.get_booster())
    shap_values = explainer(X_predict)

    fig_shap, ax = plt.subplots(figsize=(8, 4))
    shap.plots.waterfall(shap_values[0], max_display=7, show=False)
    st.pyplot(fig_shap, bbox_inches="tight", use_container_width=True)
    plt.close(fig_shap)
    st.caption(
        "🔴 Red bars indicate factors increasing pollution. 🔵 Blue bars indicate factors cleaning the air.")

with tab2:
    st.markdown(
        "**Digital Twin:** Test ecological policies and weather scenarios in real time.")

    sim_col1, sim_col2 = st.columns(2)

    curr_co = float(X_predict["co"].values[0])
    curr_temp = float(X_predict["temperature"].values[0])
    curr_wind = float(X_predict["wind_speed"].values[0])

    with sim_col1:
        sim_co = st.slider(
            "Traffic Level (CO, µg/m³)",
            min_value=0.0,
            max_value=max(500.0, curr_co * 3.0),
            value=curr_co,
            step=10.0
        )
        sim_temp = st.slider(
            "Temperature (°C)",
            min_value=min(-10.0, curr_temp - 5.0),
            max_value=max(45.0, curr_temp + 5.0),
            value=curr_temp,
            step=1.0
        )
        sim_wind = st.slider(
            "Wind Speed (km/h)",
            min_value=0.0,
            max_value=max(60.0, curr_wind * 1.5),
            value=curr_wind,
            step=1.0
        )

    with sim_col2:
        X_sim = X_predict.copy()
        X_sim["co"] = sim_co
        X_sim["temperature"] = sim_temp
        X_sim["wind_speed"] = sim_wind

        sim_pred = float(model.predict(X_sim)[0])
        sim_delta = sim_pred - predicted_pm25

        st.info("Simulation Result:")
        st.metric("Simulated PM2.5 Forecast", f"{sim_pred:.1f} µg/m³",
                  f"{sim_delta:+.1f} vs base forecast", delta_color="inverse")

        if sim_pred < 35.4 and predicted_pm25 >= 35.4:
            st.success(
                "✅ The air cleared up! Improved conditions or reduced emissions helped.")
        elif sim_pred >= 35.4:
            st.warning(
                "⚠️ The air remains hazardous. High emissions or winter inversion (cold air trapping smog).")

# ==========================================
# 6. OFFICIAL METHODOLOGY FOOTER
# ==========================================
with st.expander("ℹ️ Model Architecture & Methodology"):
    st.markdown("""
    - **Target:** PM2.5 concentration (µg/m³) 24 hours ahead, categorized via US EPA / WHO air quality thresholds.
    - **Algorithm:** Physics-Informed XGBoost Regressor with monotonic constraints (`CO: +1`, `PM2.5: +1`, `Temperature: -1`, `Wind Speed: -1`).
    - **Validation Performance (2025 Holdout Test Set):** `MAE: 4.00 µg/m³` | `RMSE: 5.32 µg/m³` (outperforming RidgeCV baseline).
    - **Data Source:** Live atmospheric & meteorological telemetry via [Open-Meteo API](https://open-meteo.com/).
    """)
