"""
baseline_model.py
------------------
Live-demo baseline: a LightGBM forecaster on the synthetic (or real, once
swapped in) retail dataset. This is exactly baseline #3 in the report's
baseline ladder (Section 10) — proves your evaluation pipeline works
end-to-end, even before the GNN exists.

Why LightGBM first? It's the strongest simple baseline in retail forecasting
(gradient boosting won the real M5 competition), and it's fast enough to
train live in front of reviewers in well under a minute.
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# 1. Load data & feature engineering
# ---------------------------------------------------------------
df = pd.read_csv("./sales_data.csv", parse_dates=["date"])
df = df.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)

# calendar features
df["dow"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day

# lag & rolling features per product-store series (standard retail-forecasting features)
grp = df.groupby(["store_id", "product_id"])["sales"]
df["lag_7"] = grp.shift(7)
df["lag_14"] = grp.shift(14)
df["rolling_mean_7"] = df.groupby(["store_id", "product_id"])["sales"].transform(
    lambda s: s.shift(1).rolling(7).mean()
)
df["rolling_mean_28"] = df.groupby(["store_id", "product_id"])["sales"].transform(
    lambda s: s.shift(1).rolling(28).mean()
)

df = df.dropna().reset_index(drop=True)  # drop early rows with no lag history

FEATURES = [
    "store_id", "product_id", "onpromotion", "is_holiday", "is_weekend",
    "temperature", "dow", "month", "day", "lag_7", "lag_14",
    "rolling_mean_7", "rolling_mean_28",
]
TARGET = "sales"

# categorical encoding
df["category"] = df["category"].astype("category")

# ---------------------------------------------------------------
# 2. Time-based train/test split (last 28 days = test, like M5's horizon)
#    IMPORTANT: never split randomly for time series - always split by date
# ---------------------------------------------------------------
cutoff = df["date"].max() - pd.Timedelta(days=28)
train = df[df["date"] <= cutoff]
test = df[df["date"] > cutoff]

print(f"Train: {train.shape[0]:,} rows up to {cutoff.date()}")
print(f"Test:  {test.shape[0]:,} rows (last 28 days) — this is a 28-day-ahead-style holdout, matching the M5 protocol")

# ---------------------------------------------------------------
# 3. Train LightGBM
# ---------------------------------------------------------------
model = lgb.LGBMRegressor(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    objective="tweedie",     # handles zero-inflated retail demand better than plain MSE
    tweedie_variance_power=1.2,
    random_state=42,
    verbosity=-1,
)
model.fit(train[FEATURES], train[TARGET])

preds = model.predict(test[FEATURES])
preds = np.clip(preds, 0, None)

# ---------------------------------------------------------------
# 4. Metrics — WAPE and MASE, as recommended in the report (NOT MAPE)
# ---------------------------------------------------------------
def wape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))

def mase(y_true, y_pred, y_train, seasonality=7):
    naive_errors = np.abs(y_train[seasonality:] - y_train[:-seasonality])
    scale = naive_errors.mean()
    if scale == 0:
        scale = 1e-8
    return np.mean(np.abs(y_true - y_pred)) / scale

wape_score = wape(test[TARGET].values, preds)
mase_score = mase(test[TARGET].values, preds, train[TARGET].values)
rmse_score = np.sqrt(np.mean((test[TARGET].values - preds) ** 2))

# naive baseline for comparison (predict last week's same-weekday value)
naive_preds = test["lag_7"].values
naive_wape = wape(test[TARGET].values, naive_preds)

print("\n===== BASELINE RESULTS (LightGBM, Tweedie loss) =====")
print(f"WAPE : {wape_score:.4f}   (Naive baseline WAPE: {naive_wape:.4f})")
print(f"MASE : {mase_score:.4f}   (<1 means beating the naive seasonal forecast)")
print(f"RMSE : {rmse_score:.2f} units")
print(f"\nImprovement over naive: {(1 - wape_score/naive_wape) * 100:.1f}% lower WAPE")

# ---------------------------------------------------------------
# 5. Plot: actual vs predicted for one sample series
# ---------------------------------------------------------------
sample_mask = (test["store_id"] == 0) & (test["product_id"] == 3)
sample_test = test[sample_mask].sort_values("date")
sample_preds = preds[sample_mask.values]

plt.figure(figsize=(11, 4.5))
plt.plot(sample_test["date"], sample_test["sales"], label="Actual", marker="o", markersize=3)
plt.plot(sample_test["date"], sample_preds, label="LightGBM Forecast", marker="x", markersize=4)
plt.title("Baseline Forecast vs. Actual — Store 0 / Product 3 (last 28 days)")
plt.xlabel("Date"); plt.ylabel("Units sold"); plt.legend()
plt.tight_layout()
plt.savefig("./plot5_baseline_forecast.png", dpi=130)
plt.close()

# ---------------------------------------------------------------
# 6. Feature importance (talking point: "promotion/holiday already matter
#    as FEATURES here — this is exactly the baseline our GNN's factor-node
#    version needs to beat")
# ---------------------------------------------------------------
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nTop feature importances (as plain features, pre-GNN):")
print(importances.head(8))

plt.figure(figsize=(7, 5))
importances.head(8).sort_values().plot(kind="barh", color="#4C72B0")
plt.title("LightGBM Feature Importance (Baseline)")
plt.tight_layout()
plt.savefig("./plot6_feature_importance.png", dpi=130)
plt.close()

print("\nSaved plot5_baseline_forecast.png and plot6_feature_importance.png")
