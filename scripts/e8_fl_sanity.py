"""
E8 - Training-based sanity check of the accuracy proxy (R3.C1).
Runs FedAvg with and without CF (8-bit quantization) and PrF (DP-FedAvg)
over SEEDS seeds and compares measured accuracy changes with the proxy
values used by the simulator (CF -1.0, PrF -1.5 points).
Outputs: results/e8_fl_sanity_<dataset>.csv, results/e8_curves_<dataset>.csv
Set DATASET=mnist to use MNIST (downloads once).
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import time, numpy as np, pandas as pd
from flaas_sim.fl_sanity import run
from flaas_sim.params import get_params

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); os.makedirs(OUT, exist_ok=True)
SEEDS = range(int(os.environ.get("SEEDS", 8)))
Z = [float(x) for x in os.environ.get("Z", "0.1,0.2,0.3,0.35,0.4,0.5,1.0").split(",")]
DATASET = os.environ.get("DATASET", "digits")     # "digits" (bundled) or "mnist" (download)
BITS = [int(x) for x in os.environ.get("BITS", "8,4,3,2").split(",")]   # CF bit widths
p = get_params()
proxy = {"CF": p["lfaas"]["CF"]["accuracy_delta"], "PrF": p["lfaas"]["PrF"]["accuracy_delta"]}
proxy["CF+PrF"] = proxy["CF"] + proxy["PrF"]

runs = [("baseline", {})] + [("CF", {"bits": b}) for b in BITS] + [(v, {"z": z}) for z in Z for v in ("PrF", "CF+PrF")]
rows, curves = [], []
t0 = time.time()
for v, kw in runs:
    for s in SEEDS:
        a, curve = run(v, seed=s, dataset=DATASET, **kw)
        b = kw.get("bits", 8 if "CF" in v else np.nan)
        rows.append(dict(variant=v, bits=b, z=kw.get("z", np.nan), seed=s, accuracy=100 * a))
        curves += [dict(variant=v, bits=b, z=kw.get("z", np.nan), seed=s, round=r, accuracy=100 * x) for r, x in enumerate(curve)]
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, f"e8_fl_sanity_{DATASET}.csv"), index=False)
pd.DataFrame(curves).to_csv(os.path.join(OUT, f"e8_curves_{DATASET}.csv"), index=False)

base = df[df.variant == "baseline"].set_index("seed").accuracy
print(f"Baseline FedAvg accuracy: {base.mean():.1f} +/- {base.std():.1f} %  ({time.time()-t0:.0f}s total)")
print(f"{'variant':8s} {'bits':>4s} {'z':>4s} {'acc %':>11s} {'delta (paired)':>16s} {'proxy':>6s}")
for (v, b, z), g in df[df.variant != "baseline"].groupby(["variant", "bits", "z"], dropna=False):
    d = g.set_index("seed").accuracy - base
    print(f"{v:8s} {'' if np.isnan(b) else int(b):>4} {'' if np.isnan(z) else z:>4} {g.accuracy.mean():6.1f}+/-{g.accuracy.std():3.1f} {d.mean():+7.2f} +/- {d.std():4.2f} {proxy[v]:+6.1f}")
