"""
E1 - Main comparison of all orchestration strategies per intent under
+/-8 % Monte Carlo perturbation of compute, link and energy parameters.

Configurations are decided on the nominal network state and evaluated on
N_SAMPLES perturbed states. Reported: mean and 95 % interval (2.5-97.5
percentiles). Eq. (1) uses the nominal Static-FL latency and energy as
fixed references. Also runs the ablation (Selection-Only, Placement-Only).
Outputs: results/e1_samples.csv, results/e1_summary.csv
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from flaas_sim.params import get_params, LAYERS
from flaas_sim.orchestration import (static_fl, cloud_only, edge_based, rule_based, random_configs,
    exhaustive_optimal, evaluate_config, joint_cost, perturb, selection_only, placement_only)
from flaas_sim.mc_control import train_seeds, median_policy

N_SAMPLES, N_RANDOM, SEED = 200, 50, 2026
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)

p = get_params()
ref = evaluate_config(static_fl(), p)
rng = np.random.default_rng(SEED)

# Decide configurations on the nominal state
configs, mc_info = {}, {}
for name, w in p["intents"].items():
    res = train_seeds(p, w, ref)
    s, ag, cfg, c, _ = median_policy(res)
    costs = [r[3] for r in res]
    mc_info[name] = dict(median_seed=s, seed_mean=np.mean(costs), seed_std=np.std(costs))
    configs[name] = {
        "Static FL": static_fl(), "Cloud-Only": cloud_only(), "Edge-Based": edge_based(p),
        "Rule-Based": rule_based(name), "Selection-Only": selection_only(p, w, ref),
        "Placement-Only": placement_only(p, w, ref), "MC Control": cfg,
        "Exhaustive-Optimal": exhaustive_optimal(p, w, ref)[0],
    }
rand_cfgs = random_configs(p, N_RANDOM, rng)

# Evaluate on perturbed states
rows = []
for i in range(N_SAMPLES):
    q = perturb(p, rng)
    rk = [evaluate_config(c, q) for c in rand_cfgs]
    for name, w in p["intents"].items():
        for m, cfg in configs[name].items():
            k = evaluate_config(cfg, q)
            rows.append(dict(sample=i, intent=name, method=m, cost=float(joint_cost(k, w, ref)), **k))
        rc = [float(joint_cost(k, w, ref)) for k in rk]
        rows.append(dict(sample=i, intent=name, method="Random", cost=np.mean(rc),
                         **{kk: np.mean([k[kk] for k in rk]) for kk in rk[0]}))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "e1_samples.csv"), index=False)

def ci(x): return pd.Series({"mean": x.mean(), "lo": x.quantile(0.025), "hi": x.quantile(0.975)})
metrics = ["cost", "latency_ms", "energy", "comm_mb", "privacy", "accuracy", "comp_latency_ms", "comm_latency_ms"]
summ = df.groupby(["intent", "method"])[metrics].agg(["mean", lambda x: x.quantile(0.025), lambda x: x.quantile(0.975)])
summ.columns = [f"{a}_{b}" for a, b in zip(summ.columns.get_level_values(0), ["mean", "lo", "hi"] * len(metrics))]
summ.to_csv(os.path.join(OUT, "e1_summary.csv"))

# Console report
order = ["Static FL", "Cloud-Only", "Edge-Based", "Random", "Rule-Based", "Selection-Only",
         "Placement-Only", "MC Control", "Exhaustive-Optimal"]
for name in p["intents"]:
    print(f"\n{name}   (MC seeds: mean {mc_info[name]['seed_mean']:.3f} +/- {mc_info[name]['seed_std']:.3f})")
    print(f"  {'method':19s} {'cost [95% CI]':>24s} {'latency ms':>10s} {'energy':>7s} {'privacy':>7s} {'acc':>5s}  functions")
    for m in order:
        r = summ.loc[(name, m)]
        funcs = "random" if m == "Random" else ("+".join(configs[name][m]["selected"]) or "-")
        print(f"  {m:19s} {r.cost_mean:7.3f} [{r.cost_lo:6.3f},{r.cost_hi:6.3f}] {r.latency_ms_mean:10.0f} {r.energy_mean:7.1f} {r.privacy_mean:7.1f} {r.accuracy_mean:5.1f}  {funcs}")
# Improvement over Static FL on each intent's dominant metric
print("\nImprovement over Static FL (mean over samples):")
for name in p["intents"]:
    st = summ.loc[(name, "Static FL")]
    for m in ["MC Control", "Exhaustive-Optimal", "Rule-Based"]:
        r = summ.loc[(name, m)]
        print(f"  {name:19s} {m:19s} latency {100*(1-r.latency_ms_mean/st.latency_ms_mean):6.1f}%  "
              f"energy {100*(1-r.energy_mean/st.energy_mean):6.1f}%  privacy {r.privacy_mean-st.privacy_mean:+6.1f} pts")
