"""
decision_layer.py
------------------
STEP 5: turns forecasts into actual ORDER QUANTITIES with the newsvendor formula,
and explains each recommendation using the Step 4 attribution weights.

Reads ./test_predictions.csv (created by train_attribution_model.py).

THE NEWSVENDOR FORMULA (in plain words):
  - Underage cost (Cu): what you lose per unit if you run OUT (lost profit).
  - Overage cost  (Co): what you lose per unit if you have LEFTOVERS (waste).
  - Critical ratio CR = Cu / (Cu + Co)  -> the target "in-stock probability".
  - Best order = the CR-th percentile of demand
              = forecast + z * sigma,   where z = NormalInverse(CR)
                and sigma = typical forecast error (uncertainty).
  More uncertain forecast -> bigger buffer. Costlier stockouts -> bigger buffer.

UNCERTAINTY (sigma): measured per product-store from forecast errors in the
28 days BEFORE the test period ("calib" rows) - never from the test period.
"""

import numpy as np
import pandas as pd
from statistics import NormalDist

# ---------------- business parameters (edit freely, per unit) ----------------
PRICE = 1.00      # selling price
COST = 0.70       # purchase cost
SALVAGE = 0.60    # value recovered for an unsold unit (low for perishables)
HEURISTIC_BUFFER = 1.10   # the naive "forecast + 10%" rule we compare against
# -----------------------------------------------------------------------------

Cu = PRICE - COST          # lost margin per unit short
Co = COST - SALVAGE        # loss per leftover unit
CR = Cu / (Cu + Co)
z = NormalDist().inv_cdf(CR)
print(f"Underage cost={Cu:.2f}, Overage cost={Co:.2f} -> critical ratio={CR:.2f} "
      f"(target in-stock probability), z={z:.2f}\n")

df = pd.read_csv("./test_predictions.csv", parse_dates=["date"])
calib = df[df["split"] == "calib"].copy()
test = df[df["split"] == "test"].copy()

# ---- uncertainty per series from calibration-window errors ----
calib["err"] = calib["actual"] - calib["pred"]
sigma_by_series = calib.groupby("demand_idx")["err"].std().fillna(calib["err"].std())
test["sigma"] = test["demand_idx"].map(sigma_by_series).fillna(calib["err"].std())

# ---- three ordering policies ----
test["order_point"] = np.ceil(test["pred"])                              # A: order exactly the forecast
test["order_heur"] = np.ceil(test["pred"] * HEURISTIC_BUFFER)            # B: forecast + 10%
test["order_news"] = np.ceil(np.maximum(test["pred"] + z * test["sigma"], 0))  # C: newsvendor
# D: newsvendor using each series' ACTUAL past error distribution (skewed, zero-heavy) instead of a normal curve
q_by_series = calib.groupby("demand_idx")["err"].quantile(CR)
test["order_emp"] = np.ceil(np.maximum(test["pred"] + test["demand_idx"].map(q_by_series).fillna(calib["err"].quantile(CR)), 0))

def evaluate(order_col):
    q, d = test[order_col].values, test["actual"].values
    lost = np.maximum(d - q, 0)
    left = np.maximum(q - d, 0)
    return {
        "Fill rate (demand served)": 1 - lost.sum() / d.sum(),
        "In-stock days": (q >= d).mean(),
        "Lost sales (units)": lost.sum(),
        "Leftover (units)": left.sum(),
        "Total cost": Cu * lost.sum() + Co * left.sum(),
    }

results = pd.DataFrame({
    "A) Order = forecast": evaluate("order_point"),
    "B) Forecast + 10%": evaluate("order_heur"),
    "C) Newsvendor (ours)": evaluate("order_news"),
    "D) Newsvendor, actual error spread": evaluate("order_emp"),
}).T
print("=== DECISION QUALITY on the held-out test period (lower total cost = better) ===")
print(results.round(3).to_string())

best = results["Total cost"].idxmin()
print(f"\nLowest total cost: {best}")
base = results.loc["B) Forecast + 10%", "Total cost"]
for name in ["C) Newsvendor (ours)", "D) Newsvendor, actual error spread"]:
    change = (results.loc[name, "Total cost"] / base - 1) * 100
    print(f"{name} vs the '+10%' rule: total cost {change:+.1f}% ({'HIGHER' if change > 0 else 'lower'}); "
          f"in-stock days {results.loc[name, 'In-stock days']:.1%} (target {CR:.0%})")

# ---- explanation-aware recommendations ----
def explain(row):
    buffer_units = row["order_news"] - row["pred"]
    factors = {k.replace("attn_", ""): row[k] for k in row.index if k.startswith("attn_")}
    top = sorted(factors.items(), key=lambda kv: -kv[1])[:2]
    drivers = ", ".join(f"{n} ({w:.0%})" for n, w in top)
    ctx = []
    if row["is_holiday"] == 1: ctx.append("holiday")
    if row["onpromotion"] == 1: ctx.append("promotion active")
    ctx_txt = f" [today: {', '.join(ctx)}]" if ctx else ""
    eff = []
    for flag, col, nm in [("onpromotion", "pred_off_promo", "promotion"), ("is_holiday", "pred_off_holiday", "holiday")]:
        if row[flag] == 1 and col in row.index and pd.notna(row[col]):
            v = row['pred'] - row[col]
            eff.append(f"{nm} adds about {v:+.0f} units" if abs(v) >= 0.5 else f"{nm} adds less than 1 unit")
    eff_txt = f" What-if: {'; '.join(eff)}." if eff else ""
    return (f"Store {int(row['store_id'])} / Product {int(row['product_id'])} on {row['date'].date()}: "
            f"ORDER {int(row['order_news'])} units (forecast {row['pred']:.0f} + safety buffer {buffer_units:+.0f}). "
            f"Main forecast drivers: {drivers}.{ctx_txt}{eff_txt}")

test["recommendation"] = test.apply(explain, axis=1)
test.to_csv("./decision_recommendations.csv", index=False)

print("\n=== SAMPLE RECOMMENDATIONS (promotion/holiday days first) ===")
sample = pd.concat([
    test[(test["onpromotion"] == 1) | (test["is_holiday"] == 1)].head(3),
    test.head(2),
])
for r in sample["recommendation"]:
    print(" -", r)
print("\nSaved all recommendations to ./decision_recommendations.csv")
