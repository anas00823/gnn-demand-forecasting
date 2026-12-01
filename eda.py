"""
eda.py
------
Live-demo EDA: run this cell-by-cell (or as a script) to show the reviewers
you understand the data before any modeling happens.

Produces 4 plots:
  1. Overall daily sales trend (aggregated across the catalog)
  2. Holiday vs. non-holiday average sales
  3. Promotion vs. non-promotion average sales
  4. A single product-store series zoomed in, with holidays/promos marked
     (this is the plot that most directly foreshadows your GNN's factor
     nodes — say this out loud in the demo)
"""

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("./sales_data.csv", parse_dates=["date"])

print("Dataset shape:", df.shape)
print("Date range:", df["date"].min().date(), "to", df["date"].max().date())
print("Stores:", df["store_id"].nunique(), "| Products:", df["product_id"].nunique())
print("Zero-sales days:", f"{(df['sales'] == 0).mean():.1%}  <- realistic zero-inflation, like M5/Favorita")

# ---- Plot 1: overall daily sales trend ----
daily_total = df.groupby("date")["sales"].sum()
plt.figure(figsize=(11, 4))
plt.plot(daily_total.index, daily_total.values, linewidth=1)
plt.title("Total Daily Sales Across All Stores & Products")
plt.xlabel("Date"); plt.ylabel("Total units sold")
plt.tight_layout()
plt.savefig("./plot1_overall_trend.png", dpi=130)
plt.close()

# ---- Plot 2: holiday vs non-holiday average sales ----
holiday_avg = df.groupby("is_holiday")["sales"].mean()
plt.figure(figsize=(5, 4))
plt.bar(["Non-Holiday", "Holiday"], holiday_avg.values, color=["#4C72B0", "#DD8452"])
plt.title("Average Sales: Holiday vs. Non-Holiday")
plt.ylabel("Average units sold per product-store-day")
plt.tight_layout()
plt.savefig("./plot2_holiday_effect.png", dpi=130)
plt.close()

# ---- Plot 3: promotion vs non-promotion average sales ----
promo_avg = df.groupby("onpromotion")["sales"].mean()
plt.figure(figsize=(5, 4))
plt.bar(["No Promotion", "On Promotion"], promo_avg.values, color=["#55A868", "#C44E52"])
plt.title("Average Sales: Promotion vs. No Promotion")
plt.ylabel("Average units sold per product-store-day")
plt.tight_layout()
plt.savefig("./plot3_promo_effect.png", dpi=130)
plt.close()

# ---- Plot 4: one product-store series, zoomed, with factors marked ----
sample = df[(df["store_id"] == 0) & (df["product_id"] == 3)].sort_values("date").reset_index(drop=True)
plt.figure(figsize=(12, 4.5))
plt.plot(sample["date"], sample["sales"], label="Daily sales", linewidth=1.2)
holi = sample[sample["is_holiday"] == 1]
promo = sample[sample["onpromotion"] == 1]
plt.scatter(holi["date"], holi["sales"], color="orange", label="Holiday", zorder=5, s=40)
plt.scatter(promo["date"], promo["sales"], color="red", marker="x", label="Promotion active", zorder=5, s=30)
plt.title("Store 0 / Product 3 — Sales with Holiday & Promotion Markers\n(this is exactly what a holiday-node / promotion-node would attach to)")
plt.xlabel("Date"); plt.ylabel("Units sold"); plt.legend()
plt.tight_layout()
plt.savefig("./plot4_single_series_factors.png", dpi=130)
plt.close()

print("\nSaved 4 EDA plots to ./:")
print(" - plot1_overall_trend.png")
print(" - plot2_holiday_effect.png")
print(" - plot3_promo_effect.png")
print(" - plot4_single_series_factors.png")
print(f"\nHoliday effect: sales are {holiday_avg[1]/holiday_avg[0]:.2f}x higher on holidays.")
print(f"Promotion effect: sales are {promo_avg[1]/promo_avg[0]:.2f}x higher when on promotion.")
