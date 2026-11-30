import os
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")

models = ["Ridge Regression", "Random Forest"]
rmse_vals = [86.47, 172.86]
mae_vals = [52.56, 135.72]
r2_vals = [0.0978, -2.6053]

# 1. Side-by-side Error Comparison (RMSE & MAE) + R2
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))

x = np.arange(len(models))
width = 0.35

rects1 = axes[0].bar(x - width / 2, rmse_vals, width, label="RMSE (Wh)", color="#2b6cb0")
rects2 = axes[0].bar(x + width / 2, mae_vals, width, label="MAE (Wh)", color="#4299e1")
axes[0].set_title("Prediction Error Comparison (Lower is Better)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(models)
axes[0].set_ylabel("Error (Watt-hours)")
axes[0].legend()
axes[0].bar_label(rects1, fmt="%.2f", padding=3, fontsize=9)
axes[0].bar_label(rects2, fmt="%.2f", padding=3, fontsize=9)

colors_r2 = ["#2f855a", "#c53030"]
bars_r2 = axes[1].bar(models, r2_vals, width=0.45, color=colors_r2)
axes[1].axhline(0, color="black", linewidth=1)
axes[1].set_title("Test R² Score (Higher is Better)")
axes[1].set_ylabel("R² Score")
axes[1].bar_label(bars_r2, fmt="%.4f", padding=4, fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "model_metrics_comparison.png"), dpi=300)
plt.close()

# 2. Top 10 Random Forest Feature Importances
features = [
    "hour", "T3", "RH_3", "Press_mm_hg", "T8",
    "RH_2", "lights", "RH_5", "Tdewpoint", "T9"
][::-1]
importances = [
    0.2074, 0.0734, 0.0452, 0.0420, 0.0391,
    0.0390, 0.0387, 0.0382, 0.0308, 0.0298
][::-1]

plt.figure(figsize=(8.5, 4.8))
bars_fi = plt.barh(features, importances, color="#d69e2e")
plt.title("Top 10 Most Important Features (Random Forest)")
plt.xlabel("Feature Importance")
plt.bar_label(bars_fi, fmt="%.4f", padding=3, fontsize=8.5)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "rf_feature_importances.png"), dpi=300)
plt.close()

print("Saved 'model_metrics_comparison.png' and 'rf_feature_importances.png' in figures/.")
