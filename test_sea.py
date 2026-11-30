import requests
import pandas as pd

points = {
    "Caspian Sea (East)": (40.30, 50.20),
    "Baku Center (Coast)": (40.4093, 49.8671),
    "Inland West (Land)": (40.45, 49.55)
}

for name, (lat, lon) in points.items():
    url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={lat}&longitude={lon}&hourly=pm2_5,carbon_monoxide"
        f"&past_days=2&forecast_days=1&timezone=Asia%2FBaku"
    )
    data = requests.get(url, timeout=10).json()["hourly"]
    df = pd.DataFrame(data)
    print(
        f"{name:22s} | Mean PM2.5: {df['pm2_5'].mean():.2f} | Max PM2.5: {df['pm2_5'].max():.2f} | Mean CO: {df['carbon_monoxide'].mean():.1f}")
