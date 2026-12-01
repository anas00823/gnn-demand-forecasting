"""
train_attribution_model.py
----------------------------
STEP 4 of the roadmap: adds the "why" explainer on top of Step 3's model.

HOW ATTRIBUTION WORKS HERE:
For each demand node's forecast, we don't just blend its neighbors' info
blindly - we compute an explicit ATTENTION WEIGHT over 5 information
sources: [its own recent trend, its category, its store, the holiday node,
its category's promotion node]. These 5 weights sum to 1, and are exactly
the "why" we report: e.g. "62% own trend, 5% category, 3% store, 20%
holiday, 10% promotion."

WHY WE DON'T JUST TRUST THE ATTENTION WEIGHTS AS-IS:
Attention weights are a known-weak proxy for true causal importance (a
model can "look at" something without that thing actually driving the
output). So this script also runs a PERTURBATION TEST: for holiday/promo
days, we forcibly zero out the holiday (or promotion) node's information
and re-run the model, then check whether the prediction actually changes
by roughly as much as the attention weight implied. If attention says
"20% holiday" and zeroing the holiday node barely changes the prediction,
that's a red flag that the attention is decorative, not causal - exactly
the check Section 12 of the report calls for.
"""

import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.nn import HGTConv, Linear

torch.manual_seed(42)
np.random.seed(42)

# VERSION 2 CHANGES: (1) holiday/promotion sources are DAY-AWARE: on a day where the flag is 0 the
# source gets exactly 0 attention, so attention can finally tell a holiday from a normal day.
# (2) The explanation test is now a WHAT-IF test: re-forecast with the day's flag set to 0 and
# compare the predicted effect with the real sales lift. (3) --seed N for repeated runs.
# Run with:  python train_attribution_model.py --no-factor-nodes   for the ABLATION
# (factors only as GRU input features; holiday/promotion node info is switched off).
NO_FACTOR_NODES = "--no-factor-nodes" in sys.argv
TAG = "_nofactor" if NO_FACTOR_NODES else ""

SEQ_LEN = 28
TEST_DAYS = 28
HIDDEN_DIM = 16
def _arg(name, default):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
    return default

EPOCHS = _arg("--epochs", 8)   # e.g. --epochs 3
STRIDE = _arg("--stride", 3)   # use every Nth day for training windows (bigger = faster)
SEED = _arg("--seed", 42)     # different seeds = repeated runs (to see how much results move by chance)
torch.manual_seed(SEED)
np.random.seed(SEED)
if SEED != 42:
    TAG += f"_s{SEED}"

# ---------------------------------------------------------------
# 1. Load graph + data (same as Step 3)
# ---------------------------------------------------------------
graph = torch.load("./demand_graph.pt", weights_only=False)
demand_lookup = pd.read_csv("./demand_node_lookup.csv")

df = pd.read_csv("./sales_data.csv", parse_dates=["date"])
df = df.merge(demand_lookup[["store_id", "product_id", "demand_idx", "category"]],
              on=["store_id", "product_id"], suffixes=("", "_lookup"))
df = df.sort_values(["demand_idx", "date"]).reset_index(drop=True)

dates = sorted(df["date"].unique())
n_days = len(dates)
n_demand = df["demand_idx"].nunique()
date_to_idx = {d: i for i, d in enumerate(dates)}
df["day_idx"] = df["date"].map(date_to_idx)

def to_dense(col):
    arr = np.zeros((n_demand, n_days), dtype=np.float32)
    arr[df["demand_idx"].values, df["day_idx"].values] = df[col].values
    return arr

sales = to_dense("sales")
onpromo = to_dense("onpromotion")
is_holiday = to_dense("is_holiday")
temperature = to_dense("temperature")

train_end_day = n_days - TEST_DAYS
series_mean = sales[:, :train_end_day].mean(axis=1, keepdims=True)
series_std = sales[:, :train_end_day].std(axis=1, keepdims=True) + 1e-3
sales_norm = (sales - series_mean) / series_std

# category/promotion index per demand node (needed to look up the right neighbor embedding)
demand_category_idx = demand_lookup.sort_values("demand_idx")["category"].values
categories = sorted(df["category"].unique())
category_to_idx = {c: i for i, c in enumerate(categories)}
demand_cat_idx_tensor = torch.tensor([category_to_idx[c] for c in demand_category_idx], dtype=torch.long)
# FIX: raw store_id values (e.g. 1..15 or arbitrary Favorita store numbers) are NOT valid
# array positions. Map them to 0..n_store-1 using the SAME sorted order build_graph.py used.
stores_sorted = sorted(df["store_id"].unique())
store_to_idx = {s: i for i, s in enumerate(stores_sorted)}
demand_store_idx_tensor = torch.tensor(
    [store_to_idx[s] for s in demand_lookup.sort_values("demand_idx")["store_id"].values],
    dtype=torch.long,
)

# ---------------------------------------------------------------
# 2. GNN backbone (same as Step 2/3)
# ---------------------------------------------------------------
class MiniHGT(nn.Module):
    def __init__(self, metadata, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.lin_dict = nn.ModuleDict({nt: Linear(-1, hidden_dim) for nt in metadata[0]})
        self.conv1 = HGTConv(hidden_dim, hidden_dim, metadata, heads=2)
        self.conv2 = HGTConv(hidden_dim, hidden_dim, metadata, heads=2)

    def forward(self, x_dict, edge_index_dict):
        x_dict = {nt: self.lin_dict[nt](x).relu() for nt, x in x_dict.items()}
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {nt: x.relu() for nt, x in x_dict.items()}
        return self.conv2(x_dict, edge_index_dict)


FACTOR_NAMES = ["own_trend", "category", "store", "holiday", "promotion"]

class AttributionForecaster(nn.Module):
    """
    GNN + GRU exactly like Step 3, PLUS an explicit attention readout over
    5 named sources, which becomes the built-in "why" explanation.
    """
    def __init__(self, gnn, gnn_dim=HIDDEN_DIM, dyn_feat_dim=4, gru_hidden=32, attn_dim=16):
        super().__init__()
        self.gnn = gnn
        self.gru = nn.GRU(input_size=dyn_feat_dim, hidden_size=gru_hidden, batch_first=True)

        # project every source to a common dimension so they're comparable
        self.proj_trend = nn.Linear(gru_hidden, attn_dim)
        self.proj_node = nn.Linear(gnn_dim, attn_dim)
        self.attn_score = nn.Linear(attn_dim, 1)
        self.head = nn.Linear(attn_dim, 1)

    def forward(self, dyn_seq, demand_idx, cat_idx, store_idx, graph, off_holiday=False, off_promo=False):
        # WHAT-IF switches: set the flag of the day being predicted (last step of the window) to 0
        if off_holiday or off_promo:
            dyn_seq = dyn_seq.clone()
            if off_promo:
                dyn_seq[:, -1, 1] = 0.0
            if off_holiday:
                dyn_seq[:, -1, 2] = 0.0
        promo_on = dyn_seq[:, -1, 1] > 0.5     # is the predicted day a promotion day?
        holi_on = dyn_seq[:, -1, 2] > 0.5      # is the predicted day a holiday?
        if NO_FACTOR_NODES:                    # ablation: factor sources are never used
            promo_on = torch.zeros_like(promo_on)
            holi_on = torch.zeros_like(holi_on)

        node_emb = self.gnn(graph.x_dict, graph.edge_index_dict)
        cat_emb = node_emb["category"][cat_idx]
        store_emb = node_emb["store"][store_idx]
        holiday_emb = node_emb["holiday"][0].unsqueeze(0).expand(len(demand_idx), -1)
        promo_emb = node_emb["promotion"][cat_idx]  # promo node index == category index in our graph

        _, h = self.gru(dyn_seq)
        h = h.squeeze(0)

        sources = torch.stack([
            self.proj_trend(h),
            self.proj_node(cat_emb),
            self.proj_node(store_emb),
            self.proj_node(holiday_emb),
            self.proj_node(promo_emb),
        ], dim=1)  # (batch, 5, attn_dim)

        scores = self.attn_score(sources).squeeze(-1)          # (batch, 5)
        NEG = -1e9                                              # inactive factor -> attention exactly 0
        scores = torch.cat([
            scores[:, :3],
            scores[:, 3:4].masked_fill(~holi_on.unsqueeze(1), NEG),
            scores[:, 4:5].masked_fill(~promo_on.unsqueeze(1), NEG),
        ], dim=1)
        alpha = torch.softmax(scores, dim=1)                    # attention weights, sum to 1
        combined = (alpha.unsqueeze(-1) * sources).sum(dim=1)   # (batch, attn_dim)

        pred = self.head(combined).squeeze(-1)
        return pred, alpha


gnn = MiniHGT(graph.metadata())
model = AttributionForecaster(gnn)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# ---------------------------------------------------------------
# 3. Build training windows (same as Step 3)
# ---------------------------------------------------------------
def build_windows(day_range):
    X_list, y_list, idx_list = [], [], []
    for t in day_range:
        window = slice(t - SEQ_LEN + 1, t + 1)      # past sales: days up to t
        fwin = slice(t - SEQ_LEN + 2, t + 2)        # calendar flags shifted by 1: last step = TARGET day t+1 (known in advance)
        dyn = np.stack([sales_norm[:, window], onpromo[:, fwin],
                         is_holiday[:, fwin], temperature[:, fwin] / 30.0], axis=-1)
        X_list.append(dyn)
        y_list.append(sales[:, t + 1])
        idx_list.append(np.arange(n_demand))
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    idx = np.concatenate(idx_list, axis=0)
    return torch.tensor(X, dtype=torch.float), torch.tensor(y, dtype=torch.float), torch.tensor(idx, dtype=torch.long)

train_days = list(range(SEQ_LEN, train_end_day - 1, STRIDE))
test_days = list(range(train_end_day, n_days - 1))

X_train, y_train, idx_train = build_windows(train_days)
X_test, y_test, idx_test = build_windows(test_days)
print(f"Train windows: {X_train.shape[0]:,} | Test windows: {X_test.shape[0]:,}")

# ---------------------------------------------------------------
# 4. Train
# ---------------------------------------------------------------
BATCH = 512
n_train = X_train.shape[0]

for epoch in range(EPOCHS):
    model.train()
    perm = torch.randperm(n_train)
    total_loss = 0.0
    for i in range(0, n_train, BATCH):
        b = perm[i:i + BATCH]
        optimizer.zero_grad()
        cat_idx = demand_cat_idx_tensor[idx_train[b]]
        store_idx = demand_store_idx_tensor[idx_train[b]]
        pred_norm, _ = model(X_train[b], idx_train[b], cat_idx, store_idx, graph)
        target_norm = (y_train[b] - torch.tensor(series_mean[idx_train[b], 0])) / \
                      torch.tensor(series_std[idx_train[b], 0])
        loss = loss_fn(pred_norm, target_norm)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(b)
    print(f"Epoch {epoch+1}/{EPOCHS} - train MSE (normalized): {total_loss / n_train:.4f}")

# ---------------------------------------------------------------
# 5. Evaluate accuracy (same protocol as Step 3)
# ---------------------------------------------------------------
model.eval()
cat_idx_test = demand_cat_idx_tensor[idx_test]
store_idx_test = demand_store_idx_tensor[idx_test]
with torch.no_grad():
    pred_norm, alpha_test = model(X_test, idx_test, cat_idx_test, store_idx_test, graph)
mean_t = torch.tensor(series_mean[idx_test, 0])
std_t = torch.tensor(series_std[idx_test, 0])
pred = (pred_norm * std_t + mean_t).clamp(min=0).numpy()
actual = y_test.numpy()

def wape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))

print("\n===== ATTRIBUTION MODEL - ACCURACY (Step 4) =====")
print(f"WAPE: {wape(actual, pred):.4f}   (compare against LightGBM in the final evaluation tables)")

# ---------------------------------------------------------------
# 6. Attention by day type (day-aware: a factor that is not active gets weight 0)
# ---------------------------------------------------------------
test_day_for_row = np.repeat(test_days, n_demand) + 1   # +1: flags of the day being PREDICTED
holiday_flag_test = is_holiday[idx_test.numpy(), test_day_for_row]
promo_flag_test = onpromo[idx_test.numpy(), test_day_for_row]

alpha_np = alpha_test.numpy()
masks = {"normal days": (holiday_flag_test == 0) & (promo_flag_test == 0),
         "holiday days": holiday_flag_test == 1,
         "promotion days": promo_flag_test == 1}
print("\nAverage attention weight per source, by day type:")
print(f"{'Source':<12}" + "".join(f"{k:>16}" for k in masks))
for j_, name in enumerate(FACTOR_NAMES):
    vals = [alpha_np[m, j_].mean() if m.sum() > 0 else float("nan") for m in masks.values()]
    print(f"{name:<12}" + "".join(f"{v:>16.4f}" for v in vals))

torch.save(model.state_dict(), f"./attribution_model{TAG}.pt")
print(f"\nSaved model to ./attribution_model{TAG}.pt")

# ---------------------------------------------------------------
# 8. Save forecasts + attribution weights for the decision layer (Step 5)
#    "calib" rows = the 28 days BEFORE the test period (used only to measure
#    forecast error / uncertainty). "test" rows = the real holdout period.
# ---------------------------------------------------------------
def predict_units(X, idx, off_holiday=False, off_promo=False):
    idx_np = idx.numpy()
    with torch.no_grad():
        p_norm, a = model(X, idx, demand_cat_idx_tensor[idx], demand_store_idx_tensor[idx], graph,
                          off_holiday=off_holiday, off_promo=off_promo)
    p = (p_norm * torch.tensor(series_std[idx_np, 0]) + torch.tensor(series_mean[idx_np, 0])).clamp(min=0).numpy()
    return p, a.numpy()

def predict_split(day_list, split_name):
    X, y, idx = build_windows(day_list)
    idx_np = idx.numpy()
    p, a = predict_units(X, idx)
    p_off_h, _ = predict_units(X, idx, off_holiday=True)    # what if the day were NOT a holiday?
    p_off_p, _ = predict_units(X, idx, off_promo=True)      # what if there were NO promotion?
    target_day = np.repeat(day_list, n_demand) + 1
    out = pd.DataFrame({
        "split": split_name,
        "demand_idx": idx_np,
        "date": np.array(dates)[target_day],
        "actual": y.numpy(),
        "pred": p,
        "pred_off_holiday": p_off_h,
        "pred_off_promo": p_off_p,
        "is_holiday": is_holiday[idx_np, target_day],
        "onpromotion": onpromo[idx_np, target_day],
    })
    for j_, name in enumerate(FACTOR_NAMES):
        out["attn_" + name] = a[:, j_]
    return out

calib_days = list(range(train_end_day - 28, train_end_day - 1))
preds_df = pd.concat([predict_split(calib_days, "calib"), predict_split(test_days, "test")], ignore_index=True)
preds_df = preds_df.merge(demand_lookup[["demand_idx", "store_id", "product_id"]], on="demand_idx")
preds_df.to_csv(f"./test_predictions{TAG}.csv", index=False)
print(f"Saved forecasts + attribution to ./test_predictions{TAG}.csv ({len(preds_df):,} rows) - used by decision_layer.py")

# ---------------------------------------------------------------
# 7. WHAT-IF TEST (replaces the old node-masking test)
#    For each factor: forecast again with the day's flag set to 0. The difference is the
#    model's own claim about what the factor did. We compare it with what really happened.
# ---------------------------------------------------------------
def counterfactual_report(d):
    print("\n===== WHAT-IF TEST: is the model's explanation of each factor believable? =====")
    print("Predicted effect = forecast with the real flag minus forecast with the flag set to 0.")
    print("Realised lift    = actual sales on days WITH the factor minus days WITHOUT it (per series).")
    print("A believable explanation: similar size, and positive correlation across series.\n")
    for label, flag, col, min_on in [("Promotion", "onpromotion", "pred_off_promo", 3),
                                     ("Holiday", "is_holiday", "pred_off_holiday", 1)]:
        d = d.copy()
        d["eff"] = d["pred"] - d[col]
        on = d[d[flag] == 1].groupby("demand_idx").agg(n_on=("actual", "size"), a_on=("actual", "mean"), eff=("eff", "mean"))
        off = d[d[flag] == 0].groupby("demand_idx").agg(n_off=("actual", "size"), a_off=("actual", "mean"))
        m = on.join(off, how="inner")
        m = m[(m.n_on >= min_on) & (m.n_off >= 3)].copy()
        if len(m) < 3:
            print(f"{label}: too few series with this factor in the test window")
            continue
        m["lift"] = m["a_on"] - m["a_off"]
        ok = m["eff"].std() > 0 and m["lift"].std() > 0
        corr = np.corrcoef(m["eff"], m["lift"])[0, 1] if ok else float("nan")
        print(f"{label:<10}: {len(m)} series | avg predicted effect {m['eff'].mean():+.3f} units | "
              f"avg realised lift {m['lift'].mean():+.3f} units | correlation {corr:+.3f}")

counterfactual_report(preds_df[preds_df["split"] == "test"])
