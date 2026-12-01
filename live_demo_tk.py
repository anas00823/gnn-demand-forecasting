"""
live_demo_tk.py - simple desktop demo (tkinter, nothing extra to install) using the REAL trained model.

Type the last 28 days of sales (units), tick whether TOMORROW is a promotion and/or holiday, press Predict.
Shows: expected units, what-if (factor switched off), attention weights, order quantity (newsvendor).

Run inside the dataset folder (needs demand_graph.pt, demand_node_lookup.csv, sales_data.csv,
attribution_model.pt, test_predictions.csv):
    python live_demo_tk.py
"""
import os
import tkinter as tk
import warnings
from statistics import NormalDist
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.nn import HGTConv, Linear

warnings.filterwarnings("ignore")
SEQ_LEN, TEST_DAYS, HIDDEN_DIM = 28, 28, 16
FACTOR_NAMES = ["own_trend", "category", "store", "holiday", "promotion"]
FACTOR_LABELS = ["own recent trend", "product category", "store", "holiday", "promotion"]


# ---- model definition: identical to train_attribution_model.py ----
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


class AttributionForecaster(nn.Module):
    def __init__(self, gnn, gnn_dim=HIDDEN_DIM, dyn_feat_dim=4, gru_hidden=32, attn_dim=16):
        super().__init__()
        self.gnn = gnn
        self.gru = nn.GRU(input_size=dyn_feat_dim, hidden_size=gru_hidden, batch_first=True)
        self.proj_trend = nn.Linear(gru_hidden, attn_dim)
        self.proj_node = nn.Linear(gnn_dim, attn_dim)
        self.attn_score = nn.Linear(attn_dim, 1)
        self.head = nn.Linear(attn_dim, 1)

    def forward(self, dyn_seq, demand_idx, cat_idx, store_idx, graph, off_holiday=False, off_promo=False):
        if off_holiday or off_promo:
            dyn_seq = dyn_seq.clone()
            if off_promo:
                dyn_seq[:, -1, 1] = 0.0
            if off_holiday:
                dyn_seq[:, -1, 2] = 0.0
        promo_on = dyn_seq[:, -1, 1] > 0.5
        holi_on = dyn_seq[:, -1, 2] > 0.5
        node_emb = self.gnn(graph.x_dict, graph.edge_index_dict)
        cat_emb = node_emb["category"][cat_idx]
        store_emb = node_emb["store"][store_idx]
        holiday_emb = node_emb["holiday"][0].unsqueeze(0).expand(len(demand_idx), -1)
        promo_emb = node_emb["promotion"][cat_idx]
        _, h = self.gru(dyn_seq)
        h = h.squeeze(0)
        sources = torch.stack([self.proj_trend(h), self.proj_node(cat_emb), self.proj_node(store_emb),
                               self.proj_node(holiday_emb), self.proj_node(promo_emb)], dim=1)
        scores = self.attn_score(sources).squeeze(-1)
        NEG = -1e9
        scores = torch.cat([scores[:, :3],
                            scores[:, 3:4].masked_fill(~holi_on.unsqueeze(1), NEG),
                            scores[:, 4:5].masked_fill(~promo_on.unsqueeze(1), NEG)], dim=1)
        alpha = torch.softmax(scores, dim=1)
        combined = (alpha.unsqueeze(-1) * sources).sum(dim=1)
        return self.head(combined).squeeze(-1), alpha


def load_everything():
    graph = torch.load("./demand_graph.pt", weights_only=False)
    lookup = pd.read_csv("./demand_node_lookup.csv")
    df = pd.read_csv("./sales_data.csv", parse_dates=["date"])
    if "open" in df.columns:
        raise RuntimeError("This demo supports Favorita / M5 only (no 'open' column).")
    df = df.merge(lookup[["store_id", "product_id", "demand_idx", "category"]],
                  on=["store_id", "product_id"], suffixes=("", "_lookup"))
    df = df.sort_values(["demand_idx", "date"]).reset_index(drop=True)
    dates = sorted(df["date"].unique())
    n_days, n_demand = len(dates), df["demand_idx"].nunique()
    d2i = {d: i for i, d in enumerate(dates)}
    df["day_idx"] = df["date"].map(d2i)

    def dense(col):
        a = np.zeros((n_demand, n_days), dtype=np.float32)
        a[df["demand_idx"].values, df["day_idx"].values] = df[col].values
        return a

    A = {k: dense(c) for k, c in [("sales", "sales"), ("promo", "onpromotion"), ("hol", "is_holiday"), ("temp", "temperature")]}
    train_end = n_days - TEST_DAYS
    mean = A["sales"][:, :train_end].mean(axis=1)
    std = A["sales"][:, :train_end].std(axis=1) + 1e-3
    cats = sorted(df["category"].unique())
    c2i = {c: i for i, c in enumerate(cats)}
    lk = lookup.sort_values("demand_idx")
    cat_idx = torch.tensor([c2i[c] for c in lk["category"].values], dtype=torch.long)
    s2i = {s: i for i, s in enumerate(sorted(df["store_id"].unique()))}
    store_idx = torch.tensor([s2i[s] for s in lk["store_id"].values], dtype=torch.long)

    model = AttributionForecaster(MiniHGT(graph.metadata()), dyn_feat_dim=4)
    with torch.no_grad():   # one dummy pass so PyG lazy layers get their shapes, then load trained weights
        model(torch.zeros(1, SEQ_LEN, 4), torch.tensor([0]), cat_idx[:1], store_idx[:1], graph)
    model.load_state_dict(torch.load("./attribution_model.pt", map_location="cpu"))
    model.eval()

    calib = None
    if os.path.exists("./test_predictions.csv"):
        tp = pd.read_csv("./test_predictions.csv", usecols=["split", "demand_idx", "actual", "pred"])
        calib = tp[tp["split"] == "calib"].assign(err=lambda x: x["actual"] - x["pred"])
    store_info, prod_info = {}, {}
    if {"city", "state"} <= set(df.columns):
        for sid, g in df.groupby("store_id"):
            store_info[str(sid)] = f"{g['city'].iloc[0]}, {g['state'].iloc[0]}"
    for pid, g in df.groupby("product_id"):
        prod_info[str(pid)] = str(g["category"].iloc[0])
    return dict(graph=graph, lookup=lk, A=A, dates=dates, n_days=n_days, mean=mean, std=std,
                cat_idx=cat_idx, store_idx=store_idx, model=model, calib=calib,
                store_info=store_info, prod_info=prod_info)


def forecast(S, i, units28, promo, holiday, off_promo=False, off_holiday=False):
    n, A = S["n_days"], S["A"]
    sales_norm = (np.asarray(units28, dtype=np.float32) - S["mean"][i]) / S["std"][i]
    promo_f = np.concatenate([A["promo"][i, n - 27:n], [float(promo)]])      # last step = TOMORROW
    hol_f = np.concatenate([A["hol"][i, n - 27:n], [float(holiday)]])
    temp_f = np.concatenate([A["temp"][i, n - 27:n], [A["temp"][i, n - 1]]]) / 30.0
    X = torch.tensor(np.stack([sales_norm, promo_f, hol_f, temp_f], axis=-1)[None], dtype=torch.float)
    idx = torch.tensor([i])
    with torch.no_grad():
        p, a = S["model"](X, idx, S["cat_idx"][idx], S["store_idx"][idx], S["graph"],
                          off_holiday=off_holiday, off_promo=off_promo)
    return max(float(p.item() * S["std"][i] + S["mean"][i]), 0.0), a[0].numpy()


# ------------------------------- window -------------------------------
class App:
    def __init__(self, root):
        self.root = root
        root.title("Demand Forecasting Demo")
        self.S = None
        self.entries = []
        ttk.Label(root, text="Loading data and trained model ... please wait", font=("Segoe UI", 12)).pack(padx=30, pady=30)
        root.update()
        try:
            self.S = load_everything()
        except Exception as e:
            messagebox.showerror("Could not load", f"{e}\n\nRun this from the dataset folder with demand_graph.pt, "
                                 "demand_node_lookup.csv, sales_data.csv and attribution_model.pt.")
            root.destroy()
            return
        for w in root.winfo_children():
            w.destroy()
        self.build()

    def build(self):
        r, S = self.root, self.S
        lk = S["lookup"]
        pad = dict(padx=8, pady=4)
        top = ttk.Frame(r); top.pack(fill="x", **pad)
        ttk.Label(top, text="Store:").pack(side="left")
        self.store = ttk.Combobox(top, values=sorted(lk["store_id"].unique().tolist()), width=8, state="readonly")
        self.store.pack(side="left", padx=6)
        ttk.Label(top, text="Product:").pack(side="left")
        self.prod = ttk.Combobox(top, width=12, state="readonly")
        self.prod.pack(side="left", padx=6)
        self.store.bind("<<ComboboxSelected>>", self.on_store)
        self.prod.bind("<<ComboboxSelected>>", self.on_item)

        self.desc = ttk.Label(r, text="", foreground="#333", font=("Segoe UI", 9, "italic"))
        self.desc.pack(anchor="w", padx=10)

        box = ttk.LabelFrame(r, text="1. Sales of the last 28 days (units) - you can edit any number")
        box.pack(fill="x", **pad)
        for k in range(28):
            cell = ttk.Frame(box); cell.grid(row=k // 7, column=k % 7, padx=3, pady=2)
            lab = ttk.Label(cell, text="", font=("Segoe UI", 8)); lab.pack()
            e = ttk.Entry(cell, width=7, justify="center"); e.pack()
            self.entries.append((lab, e))

        mid = ttk.LabelFrame(r, text="2. Tomorrow - what is special about it?")
        mid.pack(fill="x", **pad)
        self.v_promo, self.v_hol = tk.BooleanVar(), tk.BooleanVar()
        self.tom_label = ttk.Label(mid, text=""); self.tom_label.pack(side="left", padx=6)
        ttk.Checkbutton(mid, text="Promotion on this product", variable=self.v_promo).pack(side="left", padx=10)
        ttk.Checkbutton(mid, text="Holiday / event", variable=self.v_hol).pack(side="left", padx=10)

        cost = ttk.LabelFrame(r, text="3. Cost assumptions (per unit, assumed - not real company data)")
        cost.pack(fill="x", **pad)
        self.price, self.cost, self.salv = (tk.StringVar(value=v) for v in ("1.00", "0.70", "0.60"))
        for text, var in [("Selling price", self.price), ("Purchase cost", self.cost), ("Salvage value", self.salv)]:
            ttk.Label(cost, text=text).pack(side="left", padx=(8, 2))
            ttk.Entry(cost, textvariable=var, width=6).pack(side="left")
        ttk.Label(cost, foreground="#555", font=("Segoe UI", 8),
                  text="   Salvage = money you still get back for ONE unsold unit (discount sale / return to supplier). Shop owner gives these 3 numbers."
                  ).pack(side="left", padx=8)

        ttk.Button(r, text="PREDICT", command=self.predict).pack(pady=6)

        self.out = ttk.LabelFrame(r, text="Result")
        self.out.pack(fill="both", expand=True, **pad)
        self.big = ttk.Label(self.out, text="Press PREDICT", font=("Segoe UI", 14, "bold")); self.big.pack(anchor="w", padx=8, pady=4)
        self.canvas = tk.Canvas(self.out, width=640, height=150, bg="white", highlightthickness=1, highlightbackground="#ccc")
        self.canvas.pack(padx=8, pady=4)
        self.whatif = ttk.Label(self.out, text="", justify="left"); self.whatif.pack(anchor="w", padx=8)
        att = ttk.Frame(self.out); att.pack(anchor="w", padx=8, pady=4)
        ttk.Label(att, text="Attention weights (what the model looked at):").grid(row=0, column=0, columnspan=3, sticky="w")
        self.bars = []
        for j, name in enumerate(FACTOR_LABELS):
            ttk.Label(att, text=name, width=18).grid(row=j + 1, column=0, sticky="w")
            pb = ttk.Progressbar(att, length=240, maximum=1.0); pb.grid(row=j + 1, column=1, padx=4)
            val = ttk.Label(att, text="", width=7); val.grid(row=j + 1, column=2)
            self.bars.append((pb, val))
        self.order = ttk.Label(self.out, text="", justify="left", font=("Segoe UI", 10)); self.order.pack(anchor="w", padx=8, pady=4)
        ttk.Label(self.out, wraplength=640, foreground="#a05a00", justify="left",
                  text="Honest note: in our tests the promotion what-if matched real lifts on Favorita only; the holiday "
                       "what-if was not reliable and attention weights changed between seeds. Use them as hints, not proof."
                  ).pack(anchor="w", padx=8, pady=4)

        self.store.current(0)
        self.on_store()

    def on_store(self, _=None):
        lk = self.S["lookup"]
        prods = sorted(lk[lk["store_id"].astype(str) == str(self.store.get())]["product_id"].unique().tolist())
        self.prod["values"] = prods
        self.prod.current(0)
        self.on_item()

    def on_item(self, _=None):
        S, lk = self.S, self.S["lookup"]
        row = lk[(lk["store_id"].astype(str) == str(self.store.get())) & (lk["product_id"].astype(str) == str(self.prod.get()))]
        self.i = int(row["demand_idx"].iloc[0])
        sname = S["store_info"].get(str(self.store.get()), "")
        pcat = S["prod_info"].get(str(self.prod.get()), "")
        self.desc.config(text=f"Store {self.store.get()} = a shop ({sname or 'location not in data'})   |   "
                              f"Product {self.prod.get()} = an item code, product group: {pcat}")
        n = S["n_days"]
        real = S["A"]["sales"][self.i, n - 28:n]
        dts = pd.to_datetime(S["dates"][n - 28:n])
        for k, (lab, e) in enumerate(self.entries):
            lab.config(text=dts[k].strftime("%d-%b"))
            e.delete(0, "end"); e.insert(0, f"{real[k]:.0f}")
        tom = pd.to_datetime(S["dates"][n - 1]) + pd.Timedelta(days=1)
        self.tom_label.config(text=f"Tomorrow = {tom.date()}")
        self.dts = dts

    def predict(self):
        try:
            units = np.array([max(float(e.get()), 0.0) for _, e in self.entries])
            price, cost, salv = float(self.price.get()), float(self.cost.get()), float(self.salv.get())
        except ValueError:
            messagebox.showerror("Input error", "Please enter numbers only."); return
        if not (price > cost > salv >= 0):
            messagebox.showerror("Input error", "Need: price > cost > salvage >= 0."); return
        S, i = self.S, self.i
        promo, hol = self.v_promo.get(), self.v_hol.get()
        pred, attn = forecast(S, i, units, promo, hol)
        self.big.config(text=f"Expected demand tomorrow: {pred:.1f} units   (last-28-day average: {units.mean():.1f})")
        self.draw(units, pred)

        lines = []
        if promo:
            p_off, _ = forecast(S, i, units, promo, hol, off_promo=True)
            lines.append(f"What-if WITHOUT promotion: {p_off:.1f} units  ->  the model says the promotion adds {pred - p_off:+.1f} units")
        if hol:
            h_off, _ = forecast(S, i, units, promo, hol, off_holiday=True)
            lines.append(f"What-if WITHOUT holiday:   {h_off:.1f} units  ->  the model says the holiday adds {pred - h_off:+.1f} units")
        if not lines:
            lines.append("No promotion or holiday ticked - tick one to see its estimated effect.")
        self.whatif.config(text="\n".join(lines))
        for (pb, val), a in zip(self.bars, attn):
            pb["value"] = float(a); val.config(text=f"{a * 100:.1f}%")

        cu, co = price - cost, cost - salv
        cr = cu / (cu + co); z = NormalDist().inv_cdf(cr)
        calib = S["calib"]
        if calib is None:
            self.order.config(text="Put test_predictions.csv in this folder to enable order recommendations."); return
        err = calib.loc[calib["demand_idx"] == i, "err"]
        sigma = err.std() if len(err) > 2 else calib["err"].std()
        q = err.quantile(cr) if len(err) > 2 else calib["err"].quantile(cr)
        self.order.config(text=(
            f"ORDER QUANTITY  (target in-stock probability {cr:.2f}; typical forecast error of this item {sigma:.1f} units)\n"
            f"   A) Order = forecast ............... {np.ceil(pred):.0f}\n"
            f"   B) Forecast + 10% ................. {np.ceil(pred * 1.10):.0f}\n"
            f"   C) Newsvendor (normal curve) ...... {np.ceil(max(pred + z * sigma, 0)):.0f}\n"
            f"   D) Newsvendor (real past errors) .. {np.ceil(max(pred + q, 0)):.0f}\n"
            f"(In our full test, C cost more than B and D was about equal to B. Costs are assumed.)"))

    def draw(self, units, pred):
        c = self.canvas; c.delete("all")
        W, H, m = 640, 150, 22
        vals = list(units) + [pred]
        top = max(max(vals) * 1.15, 1.0)
        xs = [m + k * (W - 2 * m) / 28 for k in range(29)]
        ys = [H - m - v / top * (H - 2 * m) for v in vals]
        c.create_line(m, H - m, W - m, H - m, fill="#999")
        c.create_text(m, 8, text=f"{top:.0f}", anchor="w", fill="#666", font=("Segoe UI", 8))
        for k in range(27):
            c.create_line(xs[k], ys[k], xs[k + 1], ys[k + 1], fill="#1f77b4", width=2)
        c.create_line(xs[27], ys[27], xs[28], ys[28], fill="#d62728", dash=(4, 3), width=2)
        c.create_oval(xs[28] - 5, ys[28] - 5, xs[28] + 5, ys[28] + 5, fill="#d62728", outline="")
        c.create_text(xs[28] - 8, ys[28] - 12, text=f"{pred:.1f}", anchor="e", fill="#d62728", font=("Segoe UI", 9, "bold"))
        c.create_text(W - m, H - 6, text="blue = last 28 days, red = tomorrow's forecast", anchor="e", fill="#666", font=("Segoe UI", 8))


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
