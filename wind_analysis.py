from scipy.stats import mannwhitneyu
import pandas as pd

df = pd.read_csv("baku_features.csv")

if "wind_direction" not in df.columns:
    raise ValueError(
        "Column 'wind_direction' is missing! Check feature_engineering.py")

# -------------------------
# Define Wind Sector
# -------------------------


def wind_sector(degree):
    if degree >= 337.5 or degree < 22.5:
        return "N"
    elif degree < 67.5:
        return "NE"
    elif degree < 112.5:
        return "E"
    elif degree < 157.5:
        return "SE"
    elif degree < 202.5:
        return "S"
    elif degree < 247.5:
        return "SW"
    elif degree < 292.5:
        return "W"
    else:
        return "NW"


df["wind_sector"] = df["wind_direction"].apply(wind_sector)

# -------------------------
# Khazri (North) vs Gilavar (South)
# -------------------------


def wind_type(sector):
    if sector in ["N", "NE", "NW"]:
        return "Khazri"
    elif sector in ["S", "SE", "SW"]:
        return "Gilavar"
    else:
        return "Other"


df["wind_type"] = df["wind_sector"].apply(wind_type)

# -------------------------
# Statistical Analysis
# -------------------------
print("\n=== Wind Impact Analysis on PM2.5 in Baku ===")

strong = df[df["wind_speed"] > 6]
strong_stats = (
    strong.groupby("wind_type")
    .agg(
        pm2_5_mean=("pm2_5", "mean"),
        pm2_5_median=("pm2_5", "median"),
        wind_speed_mean=("wind_speed", "mean"),
        observations=("pm2_5", "count")
    ).reset_index()
)

print("\nKhazri vs Gilavar during strong wind (>6 m/s):")
print(strong_stats.to_string(index=False))

# Mann-Whitney U test (Non-parametric test for PM2.5)
khazri = df[df["wind_type"] == "Khazri"]["pm2_5"]
gilavar = df[df["wind_type"] == "Gilavar"]["pm2_5"]

stat, p_value = mannwhitneyu(khazri, gilavar, alternative="two-sided")

print("\n--- Statistical Test (Mann-Whitney U) ---")
print(f"U-statistic: {stat:.2f}")
print(f"p-value:     {p_value:.2e}")

if p_value < 0.05:
    print("Conclusion: The difference is statistically significant (p < 0.05). Wind type affects pollution.")
else:
    print("Conclusion: No statistically significant difference found (p >= 0.05).")
