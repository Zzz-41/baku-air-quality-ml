import pandas as pd

# Read data, skipping Open-Meteo metadata
air = pd.read_csv("air-meteo.csv", skiprows=4, header=None)
weather = pd.read_csv("weather-meteo.csv", skiprows=4, header=None)

air.columns = ["datetime", "pm10", "pm2_5", "co", "no2", "so2", "o3"]
weather.columns = ["datetime", "temperature", "humidity",
                   "pressure", "wind_speed", "wind_direction", "rain"]

# Strict typing and sorting before merging to prevent time series leakage
for df in [air, weather]:
    df["datetime"] = pd.to_datetime(df["datetime"])
    df.sort_values("datetime", inplace=True)

# Inner merge on exact datetime match
dataset = pd.merge(air, weather, on="datetime", how="inner")

print(f"Merged dataset shape: {dataset.shape}")
print("\nMissing values in data:")
print(dataset.isnull().sum())

dataset.to_csv("baku_dataset.csv", index=False)
print("\nFile baku_dataset.csv successfully saved!")
