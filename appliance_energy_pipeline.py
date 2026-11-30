import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# --- 1. Configuration & Setup ---
DATA_PATH = os.path.join("data", "energydata_complete.csv")
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")

# --- 2. Load & Inspect Data ---
df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
print("Missing values per column:", df.isna().sum().sum())

# Parse timestamp and engineer time-based features
df["date"] = pd.to_datetime(df["date"])
df["hour"] = df["date"].dt.hour
df["day_of_week"] = df["date"].dt.dayofweek  # 0 = Monday, 6 = Sunday
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

target_col = "Appliances"
print("\nTarget ('Appliances') summary (Wh):")
print(df[target_col].describe())

# --- 3. Exploratory Data Analysis (EDA) & Visualizations ---
# Plot 1: Distribution of target variable
plt.figure(figsize=(8, 4.5))
sns.histplot(df[target_col], bins=60, kde=True, color="#2b6cb0")
plt.title("Distribution of Appliance Energy Consumption (Wh)")
plt.xlabel("Appliances Energy (Wh)")
plt.ylabel("Count (10-min intervals)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "appliances_distribution.png"), dpi=300)
plt.close()

# Plot 2: Average energy consumption by hour of day
hourly_mean = df.groupby("hour")[target_col].mean()
plt.figure(figsize=(8, 4.5))
hourly_mean.plot(kind="bar", color="#2f855a")
plt.title("Mean Appliance Energy Consumption by Hour of Day")
plt.xlabel("Hour of Day (0–23)")
plt.ylabel("Mean Energy (Wh)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "hourly_energy.png"), dpi=300)
plt.close()

# Plot 3: Correlation heatmap of key numeric features with target
corr_cols = [
    target_col, "lights", "T1", "RH_1", "T2", "RH_2",
    "T3", "RH_3", "T_out", "RH_out", "Windspeed", "hour"
]
available_corr_cols = [c for c in corr_cols if c in df.columns]
plt.figure(figsize=(10, 8))
sns.heatmap(
    df[available_corr_cols].corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    square=True
)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "correlation_heatmap.png"), dpi=300)
plt.close()

# --- 4. Preprocessing & Chronological Train/Test Split ---
# Drop raw 'date' string/datetime after extracting time features
feature_cols = [c for c in df.columns if c not in ["date", target_col]]
X = df[feature_cols]
y = df[target_col]

# Chronological split (80% earlier time periods, 20% later time periods)
# shuffle=False preserves time order to avoid future-to-past data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

print(f"\nTraining samples: {len(X_train)} | Testing samples: {len(X_test)}")

# --- 5. Define & Train Models ---
# Model 1: Ridge Regression (with feature scaling inside Pipeline)
ridge_model = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=10.0, random_state=42))
])

# Model 2: Random Forest Regressor
rf_model = RandomForestRegressor(
    n_estimators=150,
    max_depth=18,
    min_samples_leaf=5,
    n_jobs=-1,
    random_state=42
)

models = {
    "Ridge Regression": ridge_model,
    "Random Forest Regressor": rf_model
}

results = []
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    predictions[name] = y_pred

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "RMSE (Wh)": round(rmse, 2),
        "MAE (Wh)": round(mae, 2),
        "R2": round(r2, 4)
    })

results_df = pd.DataFrame(results)
print("\n--- Test Set Evaluation ---")
print(results_df.to_string(index=False))

# --- 6. Feature Importance (Random Forest) ---
rf_importances = pd.Series(
    rf_model.feature_importances_, index=feature_cols
).sort_values(ascending=False)

print("\nTop 10 Most Important Features (Random Forest):")
print(rf_importances.head(10).round(4))

# --- 7. Visual Comparison: Actual vs. Predicted (First 300 Test Points) ---
plt.figure(figsize=(10, 4.5))
plt.plot(y_test.values[:300], label="Actual", linewidth=1.8, color="#1a202c")
plt.plot(
    predictions["Ridge Regression"][:300],
    label="Ridge Regression",
    linewidth=1.2,
    linestyle="--",
    color="#3182ce"
)
plt.plot(
    predictions["Random Forest Regressor"][:300],
    label="Random Forest",
    linewidth=1.2,
    alpha=0.85,
    color="#d69e2e"
)
plt.title("Actual vs. Predicted Appliance Energy (First 300 Test Samples)")
plt.xlabel("Test Sample Index (10-min steps)")
plt.ylabel("Appliances Energy (Wh)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "model_comparison.png"), dpi=300)
plt.close()

print(f"\nDone! Figures saved to '{FIG_DIR}/'.")
