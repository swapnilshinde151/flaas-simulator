"""
E3 - End-to-end intent trace for the latency-critical intent (R2.C3).
E6 - Sensitivity to the dominant intent weight, +/-5 and +/-10 pp (R3.C7a).
E7 - Hybrid intent 'latency-critical + high accuracy' with hard constraints
     L <= Lmax and A >= Amin; constraint satisfaction, infeasibility
     detection and latency-accuracy front (R3.C7b).
Outputs: results/e3_trace.csv, results/e6_weights.csv, results/e7_hybrid.csv, results/e7_front.csv
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
from flaas_sim.params import get_params, LAYERS
from flaas_sim.orchestration import (static_fl, exhaustive_optimal, evaluate_config, joint_cost, enumerate_all)
from flaas_sim.mc_control import train_seeds, median_policy

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); os.makedirs(OUT, exist_ok=True)
p = get_params(); ref = evaluate_config(static_fl(), p)
PARTS = sys.argv[1:] or ["e3", "e6", "e7"]
cols, store = enumerate_all(p); A = pd.DataFrame(cols)
print(f"Design space: {len(A)} configurations")

def run_e3():
    print("\n=== E3: latency-critical intent trace ===")
    w = p["intents"]["Latency-Critical"]
    cons = {"latency_max": 0.8 * ref["latency_ms"], "energy_max": 1.1 * ref["energy"], "privacy_min": ref["privacy"]}
    feas = A[(A.latency_ms <= cons["latency_max"]) & (A.energy <= cons["energy_max"]) & (A.privacy >= cons["privacy_min"])]
    res = train_seeds(p, w, ref, constraints=cons)
    s, ag, cfg, c, k = median_policy(res)
    trace = [
        ("Intent", "Latency-critical XR training: minimize end-to-end FL latency"),
        ("Constraints", f"L <= {cons['latency_max']:.0f} ms (0.8 x Static), E <= {cons['energy_max']:.1f} (1.1 x Static), P >= {cons['privacy_min']:.1f} (Static)"),
        ("Weights (wL,wE,wP,wA)", f"({w['wL']}, {w['wE']}, {w['wP']}, {w['wA']})"),
        ("Feasible set", f"{len(feas)} of {len(A)} configurations ({100*len(feas)/len(A):.2f}%)"),
        ("Selected functions", "+".join(cfg["selected"]) or "-"),
        ("Placement", ", ".join(f"{f}:{LAYERS[l]}" for f, l in zip(cfg["workflow"], cfg["placement"]))),
        ("KPIs (orchestrator)", f"L={k['latency_ms']:.0f} ms, E={k['energy']:.1f}, P={k['privacy']:.1f}, A={k['accuracy']:.1f}"),
        ("KPIs (Static FL)", f"L={ref['latency_ms']:.0f} ms, E={ref['energy']:.1f}, P={ref['privacy']:.1f}, A={ref['accuracy']:.1f}"),
        ("Constraints met", str(k["latency_ms"] <= cons["latency_max"] and k["energy"] <= cons["energy_max"] and k["privacy"] >= cons["privacy_min"])),
    ]
    pd.DataFrame(trace, columns=["step", "value"]).to_csv(os.path.join(OUT, "e3_trace.csv"), index=False)
    for a, b in trace: print(f"  {a:22s} {b}")



def run_e6():
    print("\n=== E6: dominant-weight sensitivity ===")
    rows = []
    for name, w0 in [(n, v) for n, v in p["intents"].items() if os.environ.get("INTENT", n) == n]:
        dom = max(w0, key=w0.get)
        for d in [-0.10, -0.05, 0.0, 0.05, 0.10]:
            w = dict(w0); new = w0[dom] + d
            others = {kk: v for kk, v in w0.items() if kk != dom}
            tot = sum(others.values())
            for kk in others: w[kk] = others[kk] * (1 - new) / tot
            w[dom] = new
            r = train_seeds(p, w, ref); s_, ag_, cfg_, c_, k_ = median_policy(r)
            ex_cfg, ex_k, ex_c = exhaustive_optimal(p, w, ref)
            st = float(joint_cost(ref, w, ref))
            metric = {"wL": "latency_ms", "wE": "energy", "wP": "privacy"}[dom]
            gain = (100 * (1 - k_[metric] / ref[metric])) if metric != "privacy" else (k_[metric] - ref[metric])
            rows.append(dict(intent=name, dominant=dom, delta_pp=round(100 * d), weight=round(new, 3),
                             static_cost=st, mc_cost=c_, opt_cost=ex_c, mc_gain_vs_static_pct=100 * (st - c_) / abs(st),
                             target_metric_gain=gain, mc_funcs="+".join(cfg_["selected"]), opt_funcs="+".join(ex_cfg["selected"])))
            print(f"  {name:19s} {dom}={new:.2f}  MC {c_:7.3f}  opt {ex_c:7.3f}  static {st:7.3f}  target gain {gain:6.1f}  MC:{'+'.join(cfg_['selected'])}  opt:{'+'.join(ex_cfg['selected'])}")
    f = os.path.join(OUT, "e6_weights.csv")
    pd.DataFrame(rows).to_csv(f, index=False, mode="a", header=not os.path.exists(f))



def run_e7():
    print("\n=== E7: hybrid intent latency-critical + high accuracy ===")
    w = p["intents"]["Latency-Critical"]
    # latency-accuracy front over the whole design space
    levels = sorted(A.accuracy.unique())
    front = pd.DataFrame([dict(accuracy_min=a, min_latency_ms=A.loc[A.accuracy >= a, "latency_ms"].min(),
                               n=int((A.accuracy >= a).sum())) for a in levels])
    front.to_csv(os.path.join(OUT, "e7_front.csv"), index=False)
    print("  Latency-accuracy front (min achievable latency subject to A >= level):")
    for _, r in front.iterrows(): print(f"    A>={r.accuracy_min:5.1f}  min L={r.min_latency_ms:7.0f} ms  ({r.n} configs)")
    rows = []
    for amin in [float(x) for x in os.environ.get("AMIN", "84.5,85,85.5").split(",")]:
        for lfrac in [0.6, 0.7, 0.8, 1.0]:
            cons = {"latency_max": lfrac * ref["latency_ms"], "accuracy_min": amin}
            ex_cfg, ex_k, ex_c = exhaustive_optimal(p, w, ref, constraints=cons)
            feasible = ex_cfg is not None
            r = train_seeds(p, w, ref, constraints=cons)
            sat = [x[4]["latency_ms"] <= cons["latency_max"] and x[4]["accuracy"] >= amin for x in r]
            s_, ag_, cfg_, c_, k_ = median_policy(r)
            rows.append(dict(accuracy_min=amin, latency_max_frac=lfrac, latency_max_ms=cons["latency_max"],
                             feasible=feasible, opt_cost=ex_c, opt_funcs="+".join(ex_cfg["selected"]) if feasible else "",
                             mc_cost=c_, mc_funcs="+".join(cfg_["selected"]), mc_latency=k_["latency_ms"],
                             mc_accuracy=k_["accuracy"], mc_satisfaction_rate=np.mean(sat)))
            print(f"  Amin={amin:4.1f} Lmax={lfrac:.1f}xStatic  feasible={str(feasible):5s}  "
                  f"opt={'%.3f' % ex_c if feasible else '  -  '} ({'+'.join(ex_cfg['selected']) if feasible else '-'})  "
                  f"MC={c_:.3f} ({'+'.join(cfg_['selected']) or '-'}) L={k_['latency_ms']:.0f} A={k_['accuracy']:.1f}  seeds satisfied {np.mean(sat):.0%}")
    f = os.path.join(OUT, "e7_hybrid.csv")
    pd.DataFrame(rows).to_csv(f, index=False, mode="a", header=not os.path.exists(f))


if __name__ == "__main__":
    for part in PARTS:
        {"e3": run_e3, "e6": run_e6, "e7": run_e7}[part]()
