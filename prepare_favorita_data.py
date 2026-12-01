"""
prepare_favorita_data.py
--------------------------
Reshapes the REAL Favorita Kaggle files into the exact schema our existing
eda.py / baseline_model.py scripts already expect:

    date, store_id, product_id, category, sales, onpromotion,
    is_holiday, is_weekend, temperature

WHERE TO GET THE FILES:
https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/data
Download: train.csv, stores.csv, items.csv, holidays_events.csv, oil.csv
Put them all in one folder and set RAW_DATA_DIR below to point at it.

SCOPE (edit these to change how much data you load):
train.csv has ~125 million rows across ~4.5 years and 54 stores — too much
for a laptop demo. We slice it down to a manageable subset by default.
"""

import pandas as pd
import numpy as np
import os

# ---------------------------------------------------------------
# CONFIG — edit these
# ---------------------------------------------------------------
RAW_DATA_DIR = "./favorita_raw"      # folder where you put the downloaded Kaggle files
OUTPUT_PATH = "./sales_data.csv"      # same filename eda.py / baseline_model.py expect
DATE_START = "2016-01-01"             # keep the slice small for a laptop
DATE_END = "2017-08-15"               # full dataset ends 2017-08-15
N_STORES = 15                         # use first N stores (out of 54) to keep it manageable
N_ITEMS = 200                         # use top-N best-selling items to keep it manageable

# ---------------------------------------------------------------
# 1. Load reference tables (small files, load in full)
# ---------------------------------------------------------------
stores = pd.read_csv(os.path.join(RAW_DATA_DIR, "stores.csv"))
items = pd.read_csv(os.path.join(RAW_DATA_DIR, "items.csv"))
oil = pd.read_csv(os.path.join(RAW_DATA_DIR, "oil.csv"), parse_dates=["date"])
holidays = pd.read_csv(os.path.join(RAW_DATA_DIR, "holidays_events.csv"), parse_dates=["date"])

selected_stores = stores["store_nbr"].unique()[:N_STORES]
print(f"Using {len(selected_stores)} stores: {list(selected_stores)}")

# ---------------------------------------------------------------
# 2. Load train.csv in CHUNKS (it's huge) — only keep rows we need
#    This avoids loading all ~125M rows into memory at once.
# ---------------------------------------------------------------
print("Scanning train.csv in chunks (this is the slow step, a few minutes on the real file)...")
dtypes = {
    "id": "int64",
    "store_nbr": "int16",
    "item_nbr": "int32",
    "unit_sales": "float32",
    "onpromotion": "object",  # has NaNs in the real file, cast after filtering
}
chunks = []
for chunk in pd.read_csv(
    os.path.join(RAW_DATA_DIR, "train.csv"),
    parse_dates=["date"],
    dtype=dtypes,
    chunksize=2_000_000,
):
    chunk = chunk[
        (chunk["date"] >= DATE_START)
        & (chunk["date"] <= DATE_END)
        & (chunk["store_nbr"].isin(selected_stores))
    ]
    if len(chunk):
        chunks.append(chunk)

train = pd.concat(chunks, ignore_index=True)
print(f"Rows after date/store filtering: {len(train):,}")

# keep only the top-N best-selling items within this slice (keeps it laptop-sized)
top_items = (
    train.groupby("item_nbr")["unit_sales"].sum().sort_values(ascending=False).head(N_ITEMS).index
)
train = train[train["item_nbr"].isin(top_items)]
print(f"Rows after top-{N_ITEMS}-item filtering: {len(train):,}")

train["onpromotion"] = train["onpromotion"].apply(
    lambda x: str(x).strip().lower() == "true"
).astype(int)
train["unit_sales"] = train["unit_sales"].clip(lower=0)  # a few negative values = returns in the real data

# ---------------------------------------------------------------
# 3. Merge in item category (family) and store metadata
# ---------------------------------------------------------------
df = train.merge(items[["item_nbr", "family"]], on="item_nbr", how="left")
df = df.merge(stores[["store_nbr", "city", "state"]], on="store_nbr", how="left")

# ---------------------------------------------------------------
# 4. Build is_holiday flag
#    Simplification note: a holiday is treated as "observed" if type != 'Work Day'
#    and not transferred, and applies to a store if the holiday is National,
#    or Regional/Local and matches that store's state/city.
#    (Favorita's "Transfer" rows are a known edge case — this simplified
#    version is accurate enough for a first pass; refine later if needed.)
# ---------------------------------------------------------------
observed_holidays = holidays[(holidays["type"] != "Work Day") & (holidays["transferred"] == False)]

national = set(observed_holidays[observed_holidays["locale"] == "National"]["date"])
regional = observed_holidays[observed_holidays["locale"] == "Regional"][["date", "locale_name"]]
local = observed_holidays[observed_holidays["locale"] == "Local"][["date", "locale_name"]]

df["is_holiday"] = df["date"].isin(national).astype(int)
df.loc[df.set_index(["date", "state"]).index.isin(regional.set_index(["date", "locale_name"]).index), "is_holiday"] = 1
df.loc[df.set_index(["date", "city"]).index.isin(local.set_index(["date", "locale_name"]).index), "is_holiday"] = 1

# ---------------------------------------------------------------
# 5. Merge oil price (bonus economic-factor column, not in the required
#    schema but useful later — harmless extra column for the existing scripts)
# ---------------------------------------------------------------
df = df.merge(oil, on="date", how="left")
df["dcoilwtico"] = df["dcoilwtico"].ffill().bfill()  # oil.csv has gaps on weekends/holidays

# ---------------------------------------------------------------
# 6. Weather / temperature — PLACEHOLDER
#    Favorita has no native weather data (as noted in the report). Real
#    weather requires geocoding each city + calling a free historical
#    weather API (e.g. Open-Meteo) — a separate follow-up step, not blocking
#    progress here. We fill a neutral placeholder so existing scripts still
#    run unchanged; replace this block once real weather is merged in.
# ---------------------------------------------------------------
day_of_year = df["date"].dt.dayofyear
df["temperature"] = 24 + 3 * np.sin(2 * np.pi * (day_of_year - 60) / 365)  # PLACEHOLDER, not real weather

# ---------------------------------------------------------------
# 7. Final rename/reorder to match the existing schema
# ---------------------------------------------------------------
df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)

out = df.rename(columns={
    "store_nbr": "store_id",
    "item_nbr": "product_id",
    "family": "category",
    "unit_sales": "sales",
    "dcoilwtico": "oil_price",   # bonus column
})[[
    "date", "store_id", "product_id", "category", "sales", "onpromotion",
    "is_holiday", "is_weekend", "temperature", "oil_price", "city", "state",
]]

out.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved reshaped dataset to {OUTPUT_PATH}")
print(f"Final shape: {out.shape}")
print(out.head())
print(f"\nHoliday rows: {out['is_holiday'].sum():,} | Promotion rows: {out['onpromotion'].sum():,}")
print("\nIMPORTANT: 'temperature' is a placeholder (see Section 6 comments above) — "
      "swap in real weather data before treating weather as a genuine factor node.")
