"""
E4 - Runtime reconfiguration with the QoS feedback loop (R3.C2, R3.C6, editor).

Latency-critical intent with SLA L <= 0.67 x Static-FL latency (plus the energy
and privacy limits of E3). The initially deployed configuration is the
constrained optimum on the nominal network state. Disturbance: the Regional
Edge compute capacity drops to 1 % (e.g., overloaded by other services).
Scenarios:
  S1 persistent : disturbance from round 30 to the end
  S2 transient  : disturbance only in rounds 30-31
  S3 late       : disturbance from round 95 (few rounds left)
Controllers: none, naive, event (W=3, H=10, cost-aware).
Outputs: results/e4_rounds.csv, results/e4_summary.csv
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import copy, numpy as np, pandas as pd
from flaas_sim.params import get_params, LAYERS
from flaas_sim.orchestration import static_fl, exhaustive_optimal, evaluate_config
from flaas_sim.dynamics import run_scenario, DecisionEngine

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); os.makedirs(OUT, exist_ok=True)
p = get_params(); ref = evaluate_config(static_fl(), p)
w = p["intents"]["Latency-Critical"]
SLA = 0.67 * ref["latency_ms"]
cons = {"latency_max": SLA, "energy_max": 1.1 * ref["energy"], "privacy_min": ref["privacy"]}
init, k0, _ = exhaustive_optimal(p, w, ref, constraints=cons)
print(f"SLA {SLA:.0f} ms | initial config {'+'.join(init['selected'])} L={k0['latency_ms']:.0f}")

def overload(q):
    q = copy.deepcopy(q); q["compute_score"][2] /= 100; return q
SCEN = {
    "S1 persistent": lambda t, q: overload(q) if t >= 30 else q,
    "S2 transient":  lambda t, q: overload(q) if 30 <= t <= 31 else q,
    "S3 late":       lambda t, q: overload(q) if t >= 95 else q,
}
engine = DecisionEngine(w, ref, cons, mode="mc", seed=0)
rows, summ = [], []
for sname, dist in SCEN.items():
    for ctrl in ["none", "naive", "event"]:
        recs = run_scenario(p, init, SLA, dist, ctrl, engine, rounds=100, seed=7)
        df = pd.DataFrame(recs); df["scenario"] = sname; df["controller"] = ctrl
        rows.append(df)
        onset = 30 if sname != "S3 late" else 95
        sw = df[df.event.str.contains("switch")]
        det = df[df.event.str.contains("detect")]
        after = df[df["round"] >= onset]
        rec_round = None
        if len(sw):
            ok = after[(after["round"] >= sw["round"].iloc[0]) & (~after.violation)]
            rec_round = int(ok["round"].iloc[0]) if len(ok) else None
        summ.append(dict(scenario=sname, controller=ctrl,
                         violations=int(df.violation.sum()),
                         switches=len(sw),
                         detection_round=int(det["round"].iloc[0]) if len(det) else None,
                         switch_round=int(sw["round"].iloc[0]) if len(sw) else None,
                         recovery_round=rec_round,
                         switch_overhead_ms=float(df.switch_latency_ms.sum()),
                         total_time_s=df.latency_ms.sum() / 1000,
                         declined="declined" in "".join(df.event),
                         final_config=df.config.iloc[-1]))
R = pd.concat(rows); R.to_csv(os.path.join(OUT, "e4_rounds.csv"), index=False)
S = pd.DataFrame(summ); S.to_csv(os.path.join(OUT, "e4_summary.csv"), index=False)
pd.set_option("display.width", 220)
print(S.to_string(index=False))
ev = R[(R.scenario == "S1 persistent") & (R.controller == "event") & (R.event != "")]
print("\nS1 event-driven log:"); print(ev[["round", "event", "kpi_latency_ms", "latency_ms", "config", "placement"]].to_string(index=False))
