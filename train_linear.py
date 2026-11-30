import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

df = pd.read_csv("baku_features.csv")
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime")

# Drop metadata and target
X = df.drop(columns=["datetime", "target", "wind_direction"])
y = df["target"]

# Chronological split (80% Train, 20% Test)
split_idx = int(len(df) * 0.8)
X_train, y_train = X.iloc[:split_idx], y.iloc[:split_idx]
X_test, y_test = X.iloc[split_idx:], y.iloc[split_idx:]

# Scaling (Critical for Ridge Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# TimeSeriesSplit + RidgeCV to handle multicollinearity
tscv = TimeSeriesSplit(n_splits=5)
model = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0], cv=tscv)

model.fit(X_train_scaled, y_train)
predictions = model.predict(X_test_scaled)

mae = mean_absolute_error(y_test, predictions)
rmse = root_mean_squared_error(y_test, predictions)

print(f"--- Optimized Ridge Regression Results ---")
print(f"Best alpha parameter: {model.alpha_}")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

# Feature importance (Coefficients)
importance = pd.DataFrame({"feature": X.columns, "coef": model.coef_})
importance["abs_coef"] = importance["coef"].abs()
importance = importance.sort_values(
    "abs_coef", ascending=False).drop(columns=["abs_coef"])
print("\nTop 5 factors (Coefficients):")
print(importance.head().to_string(index=False))
