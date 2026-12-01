"""
build_graph.py
---------------
STEP 2 of the project roadmap: turn the flat sales_data.csv table into an
actual heterogeneous graph (PyTorch Geometric HeteroData object) with typed
nodes and typed edges, matching the architecture in Section 12 of the report.

NODE TYPES
  demand    - one node per (store_id, product_id) pair - this is what we forecast
  category  - one node per product category
  store     - one node per store
  holiday   - ONE node representing "is a holiday today" (kept simple for this
              first pass; can be split into national/regional/local once you're
              working with the real Favorita data's locale info)
  promotion - one node PER CATEGORY, representing "is category X on promotion
              today" (our data only has a binary onpromotion flag, not named
              campaigns, so category-level grouping is the simplest faithful
              choice per Section 12 of the report)

EDGE TYPES (each with an automatic reverse edge for message passing both ways)
  (demand, belongs_to, category)
  (demand, located_in, store)
  (demand, affected_by_holiday, holiday)      <- connects to EVERY demand node
  (demand, affected_by_promo, promotion)      <- connects only within its category

IMPORTANT - LEAKAGE PREVENTION (per Section 16/18 of the report):
Any node feature that summarizes historical sales (e.g. mean/std) is computed
using ONLY data up to TRAIN_CUTOFF_DATE below - never using future/test data.
"""

import pandas as pd
import numpy as np
import torch
from torch_geometric.data import HeteroData

DATA_PATH = "./sales_data.csv"
TEST_DAYS = 28  # last 28 days = holdout; node statistics must NEVER see them

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
_dates = sorted(df["date"].unique())
TRAIN_CUTOFF_DATE = _dates[-TEST_DAYS - 1]   # last day before the holdout (auto-detected for any dataset)
train_df = df[df["date"] <= TRAIN_CUTOFF_DATE]  # stats built ONLY from training period
print(f"Node statistics use data up to {pd.Timestamp(TRAIN_CUTOFF_DATE).date()} only (holdout excluded)")

demand_keys = df[["store_id", "product_id", "category"]].drop_duplicates().reset_index(drop=True)
demand_keys["demand_idx"] = demand_keys.index

categories = sorted(df["category"].unique())
category_to_idx = {c: i for i, c in enumerate(categories)}

stores = sorted(df["store_id"].unique())
store_to_idx = {s: i for i, s in enumerate(stores)}

n_demand = len(demand_keys)
n_category = len(categories)
n_store = len(stores)
n_holiday = 1          # single generic holiday node for this first pass
n_promotion = n_category  # one promotion node per category

print(f"Nodes -> demand: {n_demand}, category: {n_category}, store: {n_store}, "
      f"holiday: {n_holiday}, promotion: {n_promotion}")

# ---------------------------------------------------------------
# 2. Node features
#    demand: [mean_sales, std_sales, promo_rate, holiday_rate] from TRAIN data only
# ---------------------------------------------------------------
stats = (
    train_df.groupby(["store_id", "product_id"])
    .agg(mean_sales=("sales", "mean"), std_sales=("sales", "std"),
         promo_rate=("onpromotion", "mean"), holiday_rate=("is_holiday", "mean"))
    .reset_index()
)
demand_feat_df = demand_keys.merge(stats, on=["store_id", "product_id"], how="left").fillna(0)
demand_x = torch.tensor(
    demand_feat_df[["mean_sales", "std_sales", "promo_rate", "holiday_rate"]].values,
    dtype=torch.float,
)

# category/store/holiday/promotion features: simple learnable-embedding placeholders
# (an index each; the actual nn.Embedding lives in the model script, not here)
category_x = torch.arange(n_category).unsqueeze(1).float()
store_x = torch.arange(n_store).unsqueeze(1).float()
holiday_x = torch.zeros((n_holiday, 1))
promotion_x = torch.arange(n_promotion).unsqueeze(1).float()

# ---------------------------------------------------------------
# 3. Build HeteroData object
# ---------------------------------------------------------------
data = HeteroData()

data["demand"].x = demand_x
data["category"].x = category_x
data["store"].x = store_x
data["holiday"].x = holiday_x
data["promotion"].x = promotion_x

# keep a lookup table on the side (not part of the graph itself) so we can
# map a (store_id, product_id) back to its demand-node index later
demand_keys.to_csv("./demand_node_lookup.csv", index=False)

# --- edges: demand -> category ---
src = demand_keys["demand_idx"].values
dst = demand_keys["category"].map(category_to_idx).values
data["demand", "belongs_to", "category"].edge_index = torch.tensor(np.array([src, dst]), dtype=torch.long)
data["category", "rev_belongs_to", "demand"].edge_index = torch.tensor(np.array([dst, src]), dtype=torch.long)

# --- edges: demand -> store ---
dst_store = demand_keys["store_id"].map(store_to_idx).values
data["demand", "located_in", "store"].edge_index = torch.tensor(np.array([src, dst_store]), dtype=torch.long)
data["store", "rev_located_in", "demand"].edge_index = torch.tensor(np.array([dst_store, src]), dtype=torch.long)

# --- edges: demand -> holiday (every demand node connects to the single holiday node) ---
holiday_dst = np.zeros(n_demand, dtype=int)
data["demand", "affected_by_holiday", "holiday"].edge_index = torch.tensor(np.array([src, holiday_dst]), dtype=torch.long)
data["holiday", "rev_affected_by_holiday", "demand"].edge_index = torch.tensor(np.array([holiday_dst, src]), dtype=torch.long)

# --- edges: demand -> promotion (only within its own category - sparse, not all-to-all) ---
promo_dst = demand_keys["category"].map(category_to_idx).values  # promo node index == category index
data["demand", "affected_by_promo", "promotion"].edge_index = torch.tensor(np.array([src, promo_dst]), dtype=torch.long)
data["promotion", "rev_affected_by_promo", "demand"].edge_index = torch.tensor(np.array([promo_dst, src]), dtype=torch.long)

print("\nGraph built successfully:")
print(data)

torch.save(data, "./demand_graph.pt")
print("\nSaved graph to ./demand_graph.pt")
