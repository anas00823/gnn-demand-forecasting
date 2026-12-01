# Demand Forecasting Decision Support System Using Graph Neural Networks

Final-year B.Tech (CSE) project (NTCC), Amity University Uttar Pradesh, Lucknow.
By Mohammad Anas | [LinkedIn](https://www.linkedin.com/in/mohammad-anas-96595338a/)

## What this project does

A shop needs to guess how much of each item it will sell, so it can order the right amount. Too little means empty shelves. Too much means waste.

This project does three things:

1. **Forecasts** daily sales of each item in each store using a graph neural network (GNN).
2. **Checks the explanation.** I add holiday and promotion "factor nodes" to the graph and test whether the model really uses them. Example: if a promotion starts for an item, does the forecast go up?
3. **Suggests an order quantity** from the forecast using a newsvendor rule, which balances the cost of running out against the cost of leftover stock.

I compared the GNN against simpler methods: naive forecast, SARIMAX, LightGBM, and a GNN where the factors are plain features instead of nodes.

## Data

I used the Favorita grocery sales dataset from Kaggle: https://www.kaggle.com/c/favorita-grocery-sales-forecasting

The data is too big for GitHub, so it is not included. To use it, download it, put the files in a folder called `favorita_raw`, and run `prepare_favorita_data.py`. This creates `sales_data.csv`.

I also tested a subset of the M5 dataset (3 stores, 500 items each). I tried Rossmann as well, but my GNN did not work well there, so I left it out.

## Files

| File | What it does |
|---|---|
| `prepare_favorita_data.py` | Cleans the raw Favorita data into `sales_data.csv` |
| `build_graph.py` | Builds the graph of items, stores and factor nodes |
| `train_attribution_model.py` | Trains the GNN (with and without factor nodes) |
| `decision_layer.py` | Turns forecasts into order quantities |
| `evaluate_all.py` | Compares all models and writes the result tables |
| `run_pipeline.py` | Runs all the steps above, with several random seeds |
| `baseline_model.py` | Baseline models for comparison |
| `eda.py` | First look at the data |
| `live_demo_tk.py` | Small desktop window to try the model |
| `plots/` | Graphs used in the report |
| `results/` | Result tables and run logs |

## How to run

Python 3.13 was used.

```
pip install -r requirements.txt
python prepare_favorita_data.py
python run_pipeline.py --seeds 3 --stride 4
```

On my laptop, the full run with 3 seeds took about 2 hours.

To open the demo:

```
python live_demo_tk.py
```

## Results

Favorita dataset, 3 seeds. The score is WAPE (weighted absolute percentage error), so lower is better.

| Model | WAPE |
|---|---|
| LightGBM | 0.363 |
| GNN without factor nodes | 0.354 |
| GNN with factor nodes | 0.356 |

What I found:

- Both GNN versions are about 2% better than LightGBM.
- The holiday and promotion factor nodes did **not** improve the forecast. The difference (0.002) is smaller than the normal variation between seeds (0.005).
- The promotion what-if test looked believable: when I switch a promotion on, the forecast changes in a sensible way. The holiday test did not pass, because one generic holiday node mixes holidays that have opposite effects (for example, Christmas closure).
- The newsvendor ordering rule was not cheaper than a simple "forecast + 10%" rule.
- On the M5 subset the result was the same: factor nodes made no difference, and the GNN (0.501) was slightly behind LightGBM (0.493).

The full tables and logs are in the `results/` folder.

## Limitations

- Factor nodes did not help, so the main value of this project is the full pipeline and the honest testing, not a big accuracy gain.
- One holiday node for all holidays is too simple. Separate nodes for each type of event is a next step.
- Only Favorita and a small M5 subset were tested properly.

## Future work

- Separate holiday nodes by event type.
- More seeds and more datasets.
- Richer inputs for the factor nodes.
