"""
run_pipeline.py - runs the WHOLE project in order with one command.

  python run_pipeline.py --fast                    quick first pass (3 epochs, stride 7, 15 SARIMAX series)
  python run_pipeline.py                           full run        (8 epochs, stride 3, 30 SARIMAX series)
  python run_pipeline.py --seeds 3 --stride 4      full run repeated with 3 random seeds (slow, overnight)

Overrides: --epochs N  --stride N  --sarimax N  --seeds N
Needs sales_data.csv in this folder (from prepare_favorita_data.py).
"""
import os, subprocess, sys, time

def arg(name, default):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
    return default

fast = "--fast" in sys.argv
epochs = arg("--epochs", 3 if fast else 8)
stride = arg("--stride", 7 if fast else 3)
sarimax = arg("--sarimax", 15 if fast else 30)
seeds = arg("--seeds", 1)

if not os.path.exists("sales_data.csv"):
    sys.exit("sales_data.csv not found - run prepare_favorita_data.py first (and run this from the same folder).")

targs = ["--epochs", str(epochs), "--stride", str(stride)]
steps = [("Build graph", ["build_graph.py"]),
         ("Train GNN + factor nodes (seed 42)", ["train_attribution_model.py"] + targs),
         ("Train ablation, no factor nodes (seed 42)", ["train_attribution_model.py", "--no-factor-nodes"] + targs)]
for sd in range(1, seeds):
    steps.append((f"Train GNN + factor nodes (seed {sd})", ["train_attribution_model.py", "--seed", str(sd)] + targs))
    steps.append((f"Train ablation, no factor nodes (seed {sd})", ["train_attribution_model.py", "--no-factor-nodes", "--seed", str(sd)] + targs))
steps += [("Decision layer (newsvendor)", ["decision_layer.py"]),
          ("Full evaluation", ["evaluate_all.py", str(sarimax)])]

print(f"Mode: {'FAST' if fast else 'FULL'} | epochs={epochs} stride={stride} sarimax_series={sarimax} seeds={seeds}\n")
t0 = time.time()
for n, (name, cmd) in enumerate(steps, 1):
    print("=" * 70, f"\n{n}/{len(steps)} {name}\n" + "=" * 70, flush=True)
    t = time.time()
    r = subprocess.run([sys.executable] + cmd)
    if r.returncode != 0:
        sys.exit(f"\nFAILED at step '{name}'. Copy the error above and send it to me.")
    print(f"-- done in {(time.time() - t) / 60:.1f} min\n", flush=True)
print(f"ALL DONE in {(time.time() - t0) / 60:.1f} min. Results: evaluation_table1-4 CSVs, decision_recommendations.csv")
