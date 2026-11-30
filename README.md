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

## 🌍 Spatial Sensitivity & Limitations (`test_sea.py`)
Because Baku (`40.41° N, 49.87° E`) lies east of the CAMS European `45° E` boundary, Open-Meteo serves **CAMS Global (`0.4°` / ~40 km grid)** telemetry. An empirical spatial sensitivity test confirmed:
| Location | Mean PM2.5 (µg/m³) | Max PM2.5 (µg/m³) | Mean CO (µg/m³) |
|---|---|---|---|
| Caspian Sea (East) | 5.02 | 10.90 | 142.2 |
| **Baku Center (Coast)** | **6.81** | **15.40** | **168.3** |
| Inland West (Land) | 7.44 | 19.00 | 150.5 |

- **Key Finding:** The model accurately captures Baku's anthropogenic `CO` traffic hotspot (`168.3 µg/m³` in the city center), while coastal grid averaging slightly dilutes regional `PM2.5` compared to pure inland or street-level point sensors.
- **Future Work:** Integrating low-cost local ground IoT sensors for **spatial downscaling (bias correction)** from regional background (~40 km) to hyper-local street levels, and expanding to multi-target forecasting across all 6 criteria pollutants (`PM2.5`, `PM10`, `NO2`, `O3`, `CO`, `SO2`) for a full composite AQI.

## 🛠️ Project Structure
- `script.py` — Atmospheric and meteorological dataset merging.
- `feature_engineering.py` — Lag, cyclical, and EWMA feature generation.
- `train_linear.py` — Chronological RidgeCV baseline with StandardScaler.
- `train_xgboost.py` — Monotonic XGBoost training and `.json` model export.
- `wind_analysis.py` — Statistical Mann-Whitney U test comparing Khazri vs. Gilavar wind impacts.
- `test_sea.py` — Spatial sensitivity experiment measuring Caspian Sea dilution vs. urban CO hotspot.
- `app.py` — Production Streamlit web application.
