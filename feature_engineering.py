import pandas as pd
import numpy as np

df = pd.read_csv("baku_dataset.csv")
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

# 1. Time features (Cyclical encoding)
df["hour"] = df["datetime"].dt.hour
df["month"] = df["datetime"].dt.month
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

# 2. Historical lags
df["pm2_5_lag1"] = df["pm2_5"].shift(1)
df["pm2_5_lag24"] = df["pm2_5"].shift(24)

# 3. EWMA (Exponential Weighted Moving Average)
# Gives more weight to recent hours, helping the model react to sudden emission spikes
df["pm2_5_ewma_12h"] = df["pm2_5"].ewm(span=12, adjust=False).mean()
df["pm2_5_ewma_24h"] = df["pm2_5"].ewm(span=24, adjust=False).mean()

# 4. Wind direction (Cyclical encoding)
df["wind_direction_sin"] = np.sin(np.deg2rad(df["wind_direction"]))
df["wind_direction_cos"] = np.cos(np.deg2rad(df["wind_direction"]))

# 5. Target variable (Predicting 24 hours ahead)
df["target"] = df["pm2_5"].shift(-24)

# Drop NaN values caused by shifting
df = df.dropna().reset_index(drop=True)

# Save all columns (keeping wind_direction for wind_analysis.py)
df.to_csv("baku_features.csv", index=False)
print(f"Feature matrix shape: {df.shape}")
print("File baku_features.csv successfully saved!")
