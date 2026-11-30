import pandas as pd
import joblib
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

df = pd.read_csv("baku_features.csv")
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime")

X = df.drop(columns=["datetime", "target", "wind_direction"])
y = df["target"]

# Train (70%), Val (10%), Test (20%)
train_idx = int(len(df) * 0.7)
val_idx = int(len(df) * 0.8)

X_train, y_train = X.iloc[:train_idx], y.iloc[:train_idx]
X_val, y_val = X.iloc[train_idx:val_idx], y.iloc[train_idx:val_idx]
X_test, y_test = X.iloc[val_idx:], y.iloc[val_idx:]

# Physics-Informed ML: Monotonic Constraints
# 1 = positive correlation, -1 = negative correlation, 0 = none
constraints = {
    "co": 1,              # More CO -> More PM2.5
    "pm2_5": 1,           # Higher current PM2.5 -> Higher future PM2.5
    "temperature": -1,    # Higher temp (convection) -> Less PM2.5
    "wind_speed": -1      # Stronger wind -> Less PM2.5
}
monotone_tuple = tuple(constraints.get(col, 0) for col in X.columns)

model = XGBRegressor(
    n_estimators=2000,
    learning_rate=0.01,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5.0,
    reg_alpha=1.0,
    monotone_constraints=monotone_tuple,
    early_stopping_rounds=100,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = root_mean_squared_error(y_test, predictions)

print(f"--- XGBoost Results (with Monotonic Constraints) ---")
print(f"Stopped at tree: {model.best_iteration}")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

print("\nTop 5 important features:")
print(importance.head().to_string(index=False))

# Save the model for the Streamlit web app
model.save_model("xgboost_baku.json")
print("\nSuccess! Model saved to xgboost_baku.json")
