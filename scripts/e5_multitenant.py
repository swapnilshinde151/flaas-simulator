"""
E5 - Concurrent FL services sharing finite edge capacity (R3.C3).

Step 'lib'  : learn per-intent candidate libraries with MC control (8 seeds,
              best distinct configurations, top K by nominal cost, + Static FL).
Step 'sweep': N = 1..10 tenants with intents drawn uniformly at random
              (DRAWS random mixes per N); compare static, independent,
              proposed and (N <= 3) joint search over the libraries.
Metrics: SLA satisfaction ratio (overall and per intent), mean joint cost,
edge utilization, Jain fairness of per-tenant slowdown (alone/contended
latency), orchestration runtime.
Outputs: results/e5_libraries.pkl, results/e5_tenants.csv, results/e5_summary.csv
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import time, pickle, numpy as np, pandas as pd
from flaas_sim.params import get_params
from flaas_sim.orchestration import static_fl, exhaustive_optimal, evaluate_config, joint_cost
from flaas_sim.mc_control import MCControl
from flaas_sim.multitenant import (evaluate_tenants, greedy_assign, joint_library_search, sla_met, jain, admission_control)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); os.makedirs(OUT, exist_ok=True)
LIB = os.path.join(OUT, "e5_libraries.pkl")
p = get_params(); ref = evaluate_config(static_fl(), p)
CAP = {1: 12.0, 2: 40.0}          # compute capacity of Local / Regional Edge per round
K, DRAWS, NS = 10, 20, [1, 2, 3, 4, 6, 8, 10]
SLA = {"Latency-Critical": {"latency_max": 0.8 * ref["latency_ms"]},
       "Privacy-Aware": {"privacy_min": ref["privacy"] + 15},
       "Energy-Constrained": {"energy_max": 0.85 * ref["energy"]}}


def key(c): return (c["selected"], tuple(int(x) for x in c["placement"]))


def build_libraries():
    libs, single, t_train = {}, {}, {}
    for name, w in p["intents"].items():
        t = time.time(); pool = {}
        for s in range(8):
            ag = MCControl(p, w, ref, seed=s).train()
            for c in ag.candidates() + [ag.greedy(), ag.policy()]:
                pool[key(c)] = c
        t_train[name] = time.time() - t
        ranked = sorted(pool.values(), key=lambda c: float(joint_cost(evaluate_config(c, p), w, ref)))
        libs[name] = ranked[:K] + [static_fl()]
        single[name] = exhaustive_optimal(p, w, ref)[0]
        print(f"{name}: {len(pool)} distinct candidates, library {len(libs[name])}, training {t_train[name]:.1f}s")
    pickle.dump(dict(libs=libs, single=single, t_train=t_train), open(LIB, "wb"))


def sweep():
    d = pickle.load(open(LIB, "rb")); libs, single = d["libs"], d["single"]
    names = list(p["intents"]); rng = np.random.default_rng(11)
    alone = {n: evaluate_config(single[n], p)["latency_ms"] for n in names}
    rows, trows = [], []
    for N in NS:
        for draw in range(DRAWS):
            tenants = [(n, p["intents"][n]) for n in rng.choice(names, size=N)]
            methods = {}
            methods["static"] = ([static_fl() for _ in tenants], 0.0)
            methods["independent"] = ([single[t[0]] for t in tenants], 0.0)
            t = time.time(); ch, _ = greedy_assign(p, tenants, libs, CAP, ref, SLA); methods["proposed"] = (ch, time.time() - t)
            t = time.time(); cfg_a, flags = admission_control(p, tenants, libs, CAP, ref, SLA); rt_a = time.time() - t
            if N <= 3:
                t = time.time(); ch = joint_library_search(p, tenants, libs, CAP, ref, SLA); methods["joint_lib"] = (ch, time.time() - t)
            methods["proposed+AC"] = (cfg_a, rt_a)
            for m, (cfgs, rt) in methods.items():
                ten = [t for t, f in zip(tenants, flags) if f] if m == "proposed+AC" else tenants
                recs, load = evaluate_tenants(p, ten, cfgs, CAP, ref) if ten else ([], {1: 0, 2: 0})
                met = [sla_met(r, SLA) for r in recs]
                slow = [alone[r["intent"]] / r["latency_ms"] for r in recs]
                adm = np.mean(flags) if m == "proposed+AC" else 1.0
                if not recs:
                    rows.append(dict(N=N, draw=draw, method=m, admitted=0.0, sla_ratio=np.nan)); continue
                rows.append(dict(N=N, draw=draw, method=m, admitted=adm, violations=int(len(met) - sum(met)), sla_ratio=np.mean(met), mean_cost=np.mean([r["cost"] for r in recs]),
                                 util_LE=min(1, load[1] / CAP[1]), util_RE=min(1, load[2] / CAP[2]),
                                 jain=jain(slow), runtime_s=rt))
                for r, ok in zip(recs, met):
                    trows.append(dict(N=N, draw=draw, method=m, intent=r["intent"], sla_met=ok, cost=r["cost"],
                                      latency_ms=r["latency_ms"], energy=r["energy"], privacy=r["privacy"]))
    R = pd.DataFrame(rows); T = pd.DataFrame(trows)
    T.to_csv(os.path.join(OUT, "e5_tenants.csv"), index=False)
    S = R.groupby(["N", "method"]).mean(numeric_only=True).drop(columns="draw").reset_index()
    S.to_csv(os.path.join(OUT, "e5_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(S.round(3).to_string(index=False))
    print("\nSLA satisfaction per intent (all N):")
    print(T.groupby(["method", "intent"]).sla_met.mean().unstack().round(2))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("lib", "all"): build_libraries()
    if step in ("sweep", "all"): sweep()
