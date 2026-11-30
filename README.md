# 🌬️ Smart City Baku: AI Air Quality Forecasting System

A real-time Decision Support System (DSS) that forecasts **PM2.5** air pollution in Baku 24 hours ahead using **Physics-Informed Machine Learning** and **Explainable AI (SHAP)**.

## 🚀 Key Features
- **Live Telemetry Pipeline:** Fetches real-time atmospheric and meteorological data for Baku via Open-Meteo API and computes cyclical time encodings, lags, and exponential weighted moving averages (EWMA) on the fly.
- **Physics-Informed XGBoost:** Incorporates domain-specific monotonic constraints (e.g., convection dispersion with rising temperature, emission accumulation with CO) to prevent overfitting and ensure physically consistent predictions.
- **Explainable AI (XAI):** Real-time SHAP waterfall plots decompose every 24-hour forecast into exact feature contributions.
- **What-If Policy Simulator:** Interactive digital twin allowing users to test the impact of traffic reductions (CO), wind changes, and temperature inversions.

## 📊 Model Benchmark (Chronological 20% Holdout Test Set)
| Model | MAE (µg/m³) | RMSE (µg/m³) | Notes |
|---|---|---|---|
| RidgeCV (`TimeSeriesSplit`, `alpha=100.0`) | 4.04 | 5.41 | Strong linear baseline handling gas multicollinearity |
| **Physics-Informed XGBoost** | **4.00** | **5.32** | Best accuracy using EWMA & monotonic constraints |

## 🛠️ Project Structure
- `my_script.py` — Atmospheric and meteorological dataset merging.
- `feature_engineering.py` — Lag, cyclical, and EWMA feature generation.
- `train_linear.py` — Chronological RidgeCV baseline with StandardScaler.
- `train_xgboost.py` — Monotonic XGBoost training and `.json` model export.
- `wind_analysis.py` — Statistical Mann-Whitney U test comparing Khazri vs. Gilavar wind impacts.
- `app.py` — Production Streamlit web application.