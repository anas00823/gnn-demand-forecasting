"""
evaluate_all.py
----------------
STEP 6: compares EVERY model on the SAME rows (same stores, products, dates).

Protocol: "one-day-ahead" forecasts on the last 28 days. For each target day the
model may use all history up to the previous day + the target day's calendar
flags (holiday/promotion are known in advance). Training data ends before the test.

Models:
  1. Seasonal naive        (same weekday last week)
  2. Moving average        (mean of last 7 days)
  3. SARIMAX               (classic statistics, with promo/holiday inputs) - run on a
                           random SAMPLE of series because it fits one model per series
  4. LightGBM              (strong tabular baseline, same features)
  5. GNN, factors as features only   (ablation - run train_attribution_model.py --no-factor-nodes)
  6. GNN + factor nodes + attribution (ours)                  (run train_attribution_model.py)

Usage:  python evaluate_all.py [number_of_SARIMAX_series, default 30]
Needs:  sales_data.csv, test_predictions.csv, (optional) test_predictions_nofactor.csv
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
TEST_DAYS = 28
N_SARIMAX_SERIES = int(sys.argv[1]) if len(sys.argv) > 1 else 30
rng = np.random.default_rng(42)

# ---------------------------------------------------------------
# 1. Load data and make a COMPLETE store x product x date grid
#    (real Favorita only records rows on days with sales; missing day = 0 sales)
# ---------------------------------------------------------------
raw = pd.read_csv("./sales_data.csv", parse_dates=["date"])
if "--drop-last" in sys.argv:      # validation mode: pretend the last N days do not exist
    _dl = int(sys.argv[sys.argv.index("--drop-last") + 1])
    raw = raw[raw["date"] <= sorted(raw["date"].unique())[-_dl - 1]]
dates = sorted(raw["date"].unique())
n_days = len(dates)
train_end_day = n_days - TEST_DAYS
cutoff = dates[train_end_day]                 # training rows: date < cutoff
first_test_target = dates[train_end_day + 1]  # same target days as the GNN test

keys = raw[["store_id", "product_id"]].drop_duplicates()
grid = keys.merge(pd.DataFrame({"date": dates}), how="cross")
df = grid.merge(raw, on=["store_id", "product_id", "date"], how="left")
df["is_holiday"] = df["is_holiday"].fillna(df.groupby(["store_id", "date"])["is_holiday"].transform("max")).fillna(0)
df["temperature"] = df.groupby("date")["temperature"].transform("mean")
df["sales"] = df["sales"].fillna(0)
df["onpromotion"] = df["onpromotion"].fillna(0)
df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)
if "open" in df.columns:
    df["open"] = df["open"].fillna(0)      # Rossmann: store open/closed flag
df = df.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)

# ---------------------------------------------------------------
# 2. Features (history only: everything shifted so no future sales leak in)
# ---------------------------------------------------------------
g = df.groupby(["store_id", "product_id"])["sales"]
df["lag_1"] = g.shift(1)
df["lag_7"] = g.shift(7)
df["lag_14"] = g.shift(14)
df["roll7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
df["roll28"] = g.transform(lambda s: s.shift(1).rolling(28).mean())
df["dow"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month

train = df[df["date"] < cutoff].dropna(subset=["lag_14", "roll28"])
test = df[df["date"] >= first_test_target].copy()

FEATS = ["store_id", "product_id", "onpromotion", "is_holiday", "is_weekend", "temperature",
         "dow", "month", "lag_1", "lag_7", "lag_14", "roll7", "roll28"]
if "open" in df.columns:
    FEATS.append("open")

# ---------------------------------------------------------------
# 3. Baselines
# ---------------------------------------------------------------
test["Seasonal naive"] = test["lag_7"]
test["Moving avg (7d)"] = test["roll7"]

print("Training LightGBM...")
lgbm = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                         objective="tweedie", tweedie_variance_power=1.2,
                         random_state=42, verbosity=-1)
lgbm.fit(train[FEATS], train["sales"])
test["LightGBM"] = np.clip(lgbm.predict(test[FEATS]), 0, None)

# SARIMAX on a random sample of series (one model per series -> too slow for all)
all_keys = keys.values.tolist()
sample_idx = rng.choice(len(all_keys), size=min(N_SARIMAX_SERIES, len(all_keys)), replace=False)
sample_keys = {tuple(all_keys[i]) for i in sample_idx}
test["SARIMAX"] = np.nan
print(f"Fitting SARIMAX on {len(sample_keys)} sampled series...")
for (s, p) in sample_keys:
    sub = df[(df["store_id"] == s) & (df["product_id"] == p)].reset_index(drop=True)
    y = sub["sales"].values.astype(float)
    ex = sub[["onpromotion", "is_holiday"] + (["open"] if "open" in sub.columns else [])].values.astype(float)
    try:
        res = SARIMAX(y[:train_end_day], exog=ex[:train_end_day], order=(1, 0, 1),
                      seasonal_order=(1, 0, 0, 7), enforce_stationarity=False,
                      enforce_invertibility=False).fit(disp=False, maxiter=50)
        pred = res.apply(y, exog=ex, refit=False).get_prediction(
            start=train_end_day + 1, end=n_days - 1).predicted_mean   # one-step-ahead
        m = (test["store_id"] == s) & (test["product_id"] == p)
        test.loc[m, "SARIMAX"] = np.clip(np.asarray(pred), 0, None)
    except Exception as e:
        print(f"  SARIMAX failed for series ({s},{p}): {e}")

# ---------------------------------------------------------------
# 4. Attach the GNN predictions (from the Step 4 script)
# ---------------------------------------------------------------
def attach(path, name):
    if not os.path.exists(path):
        print(f"(skipping '{name}': {path} not found)")
        return
    p = pd.read_csv(path, parse_dates=["date"])
    p = p[p["split"] == "test"][["store_id", "product_id", "date", "pred"]].rename(columns={"pred": name})
    global test
    test = test.merge(p, on=["store_id", "product_id", "date"], how="left")

attach("./test_predictions_nofactor.csv", "GNN (factors as features)")
attach("./test_predictions.csv", "GNN + factor nodes (ours)")
if "open" in test.columns:                 # score only days when the store is open (standard for Rossmann)
    test = test[test["open"] > 0.5].copy()

# ---------------------------------------------------------------
# 5. Metrics
# ---------------------------------------------------------------
train_pairs = train.dropna(subset=["lag_7"])
if "open" in train_pairs.columns:
    train_pairs = train_pairs[train_pairs["open"] > 0.5]
mase_scale = np.abs(train_pairs["sales"] - train_pairs["lag_7"]).mean()

MODELS = [m for m in ["Seasonal naive", "Moving avg (7d)", "SARIMAX", "LightGBM",
                      "GNN (factors as features)", "GNN + factor nodes (ours)"] if m in test.columns]

def table(frame, models):
    rows = {}
    for m in models:
        f = frame.dropna(subset=[m])
        if len(f) == 0:
            continue
        y, p = f["sales"].values, f[m].values
        rows[m] = {"WAPE": np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-8),
                   "MASE": np.abs(y - p).mean() / max(mase_scale, 1e-8),
                   "RMSE": np.sqrt(((y - p) ** 2).mean()),
                   "rows": len(f)}
    return pd.DataFrame(rows).T

gnn_cols = [m for m in MODELS if m.startswith("GNN")]
common = test.dropna(subset=gnn_cols) if gnn_cols else test
sub = common[common.set_index(["store_id", "product_id"]).index.isin(sample_keys)]
event = common[(common["onpromotion"] == 1) | (common["is_holiday"] == 1)]

print("\n=== TABLE 1: all series (SARIMAX excluded - too slow to fit everywhere). Lower = better ===")
t1 = table(common, [m for m in MODELS if m != "SARIMAX"])
print(t1.round(4).to_string())

print(f"\n=== TABLE 2: the {len(sample_keys)}-series sample, ALL models incl. SARIMAX ===")
t2 = table(sub, MODELS)
print(t2.round(4).to_string())

print("\n=== TABLE 3: only EVENT days (target day is a holiday or promotion) - where factor nodes should help ===")
t3 = table(event, [m for m in MODELS if m != "SARIMAX"])
print(t3.round(4).to_string())

t1.to_csv("./evaluation_table1_all_series.csv")
t2.to_csv("./evaluation_table2_sarimax_sample.csv")
t3.to_csv("./evaluation_table3_event_days.csv")

# ---- TABLE 4: every GNN training run (different seeds) -> is the difference real or chance? ----
import glob, re
seed_rows = []
paired_diff = {}
for path in sorted(glob.glob("./test_predictions*.csv")):
    fn = os.path.basename(path)
    variant = "GNN without factor nodes" if "_nofactor" in fn else "GNN with factor nodes"
    mseed = re.search(r"_s(\d+)\.csv$", fn)
    seed = int(mseed.group(1)) if mseed else 42
    pp = pd.read_csv(path, parse_dates=["date"])
    pp = pp[pp["split"] == "test"][["store_id", "product_id", "date", "pred"]]
    f = test[["store_id", "product_id", "date", "sales", "onpromotion", "is_holiday"]].merge(pp, on=["store_id", "product_id", "date"])
    evt = f[(f["onpromotion"] == 1) | (f["is_holiday"] == 1)]
    wp = lambda g: np.abs(g["sales"] - g["pred"]).sum() / max(np.abs(g["sales"]).sum(), 1e-8)
    seed_rows.append({"variant": variant, "seed": seed, "WAPE_all": wp(f), "WAPE_event": wp(evt)})
if seed_rows:
    sd = pd.DataFrame(seed_rows).sort_values(["variant", "seed"])
    print("\n=== TABLE 4: every GNN training run (different random seeds) ===")
    print(sd.round(4).to_string(index=False))
    print("\nMean and spread over seeds:")
    print(sd.groupby("variant")[["WAPE_all", "WAPE_event"]].agg(["mean", "std", "count"]).round(4).to_string())
    piv = sd.pivot(index="seed", columns="variant", values="WAPE_all").dropna()
    if {"GNN with factor nodes", "GNN without factor nodes"} <= set(piv.columns) and len(piv) >= 1:
        diff = piv["GNN with factor nodes"] - piv["GNN without factor nodes"]
        extra = f" | std {diff.std():.4f}" if len(diff) > 1 else ""
        print(f"\nPaired WAPE difference per seed (nodes minus features; negative = nodes better): "
              f"{diff.round(4).to_dict()} | mean {diff.mean():+.4f}{extra}")
    # paired differences over seeds (all days AND event days), with t-test p and 95% CI
    paired_diff = {}
    for col, key in [("WAPE_all", "all"), ("WAPE_event", "event")]:
        pv = sd.pivot(index="seed", columns="variant", values=col).dropna()
        if {"GNN with factor nodes", "GNN without factor nodes"} <= set(pv.columns) and len(pv) >= 1:
            paired_diff[key] = (pv["GNN with factor nodes"] - pv["GNN without factor nodes"]).values
    for key, d in paired_diff.items():
        if len(d) >= 3:
            try:
                from scipy import stats
                se = d.std(ddof=1) / np.sqrt(len(d)); tcrit = stats.t.ppf(0.975, len(d) - 1)
                pval = stats.ttest_1samp(d, 0.0).pvalue
                print(f"Paired diff ({key} days), n={len(d)} seeds: mean {d.mean():+.4f} | "
                      f"95% CI [{d.mean()-tcrit*se:+.4f}, {d.mean()+tcrit*se:+.4f}] | p = {pval:.2f}")
            except Exception as e:
                print(f"(p-value/CI skipped: {e})")
    sd.to_csv("./evaluation_table4_seeds.csv", index=False)

# ---- TABLE 5: ensembles. Rule fixed in advance: simple averages, nothing tuned on test data ----
runs = {}
for path in sorted(glob.glob("./test_predictions*.csv")):
    fn = os.path.basename(path)
    variant = "without" if "_nofactor" in fn else "with"
    pp = pd.read_csv(path, parse_dates=["date"])
    pp = pp[pp["split"] == "test"][["store_id", "product_id", "date", "pred"]]
    runs[fn] = (variant, test[["store_id", "product_id", "date"]].merge(pp, on=["store_id", "product_id", "date"], how="left")["pred"].values)
if runs:
    mean_of = lambda sel: np.mean([v for (var, v) in runs.values() if sel(var)], axis=0)
    gnn_with, gnn_without, gnn_all = mean_of(lambda v: v == "with"), mean_of(lambda v: v == "without"), mean_of(lambda v: True)
    cands = {
        "LightGBM (single model)": test["LightGBM"].values,
        "GNN with factor nodes: mean of seeds": gnn_with,
        "GNN without factor nodes: mean of seeds": gnn_without,
        "All GNN runs: mean": gnn_all,
        "ENSEMBLE: all GNN runs + LightGBM (50/50)": 0.5 * gnn_all + 0.5 * test["LightGBM"].values,
    }
    evt_mask = ((test["onpromotion"] == 1) | (test["is_holiday"] == 1)).values
    def score(p, mask):
        ok = mask & ~np.isnan(p)
        y, q = test["sales"].values[ok], p[ok]
        return np.abs(y - q).sum() / max(np.abs(y).sum(), 1e-8), np.abs(y - q).mean() / max(mase_scale, 1e-8), np.sqrt(((y - q) ** 2).mean())
    rows5 = {}
    for name, p in cands.items():
        w, m_, r_ = score(p, np.ones(len(test), bool)); we, _, _ = score(p, evt_mask)
        rows5[name] = {"WAPE": w, "MASE": m_, "RMSE": r_, "WAPE_event": we}
    t5 = pd.DataFrame(rows5).T
    print(f"\n=== TABLE 5: ensembles ({len(runs)} GNN runs found). Simple averages, nothing tuned ===")
    print(t5.round(4).to_string())
    t5.to_csv("./evaluation_table5_ensembles.csv")

    # ---- BOOTSTRAP: is the WAPE gap vs LightGBM real or luck? Resample whole SERIES (1000 times) ----
    ens = cands["ENSEMBLE: all GNN runs + LightGBM (50/50)"]
    ok = ~np.isnan(ens)
    key = (test["store_id"].astype(str) + "_" + test["product_id"].astype(str)).values[ok]
    y_ = test["sales"].values[ok]
    codes = pd.factorize(key)[0]; nS = codes.max() + 1
    absy = np.bincount(codes, weights=np.abs(y_), minlength=nS)
    err = {n: np.bincount(codes, weights=np.abs(y_ - cands[n].values[ok] if hasattr(cands[n], "values") else y_ - cands[n][ok]), minlength=nS)
           for n in ["LightGBM (single model)", "All GNN runs: mean", "ENSEMBLE: all GNN runs + LightGBM (50/50)"]}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, nS, size=(1000, nS))
    wape_b = {n: e[idx].sum(1) / absy[idx].sum(1) for n, e in err.items()}
    print(f"\n=== BOOTSTRAP (1000 resamples of {nS} series; negative = first model better) ===")
    for a, b in [("ENSEMBLE: all GNN runs + LightGBM (50/50)", "LightGBM (single model)"),
                 ("All GNN runs: mean", "LightGBM (single model)")]:
        d = wape_b[a] - wape_b[b]; lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{a.split(':')[0]} minus LightGBM: WAPE diff {d.mean():+.4f} | 95% CI [{lo:+.4f}, {hi:+.4f}] | "
              f"better in {(d < 0).mean()*100:.0f}% of resamples")

if "all" in paired_diff and "event" in paired_diff:
    print(f"\nABLATION (our core claim): factor nodes vs factors-as-features, MEAN over {len(paired_diff['all'])} paired seeds -> "
          f"WAPE change {paired_diff['all'].mean():+.4f} overall, {paired_diff['event'].mean():+.4f} on event days "
          f"(negative = factor nodes help).")
elif {"GNN (factors as features)", "GNN + factor nodes (ours)"} <= set(t1.index):
    d_all = t1.loc["GNN + factor nodes (ours)", "WAPE"] - t1.loc["GNN (factors as features)", "WAPE"]
    d_evt = t3.loc["GNN + factor nodes (ours)", "WAPE"] - t3.loc["GNN (factors as features)", "WAPE"]
    print(f"\nABLATION (single run only, seed 42): WAPE change {d_all:+.4f} overall, {d_evt:+.4f} on event days (negative = factor nodes help).")
print("\nSaved evaluation_table1-5 CSVs.")
