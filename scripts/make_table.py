"""
Intent -> workflow -> KPI table (LaTeX), nominal network state.
Rows: the three intents (weights only, as in E1) and the hybrid intent
'latency-critical + accuracy >= 85' (latency limit = Static-FL latency, as in E7).
Workflow and KPIs are those of the MC-control median policy; the cost gap to
the Exhaustive-Optimal configuration is reported in the last column.
Output: results/table_intents.tex and a console copy.
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from flaas_sim.params import get_params
from flaas_sim.orchestration import static_fl, exhaustive_optimal, evaluate_config
from flaas_sim.mc_control import train_seeds, median_policy

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
ABBR = ["D", "LE", "RE", "C"]
p = get_params(); ref = evaluate_config(static_fl(), p)
rows = [(n, w, None) for n, w in p["intents"].items()]
rows.append(("Hybrid (latency-critical, $A\\geq85$)", p["intents"]["Latency-Critical"],
             {"latency_max": ref["latency_ms"], "accuracy_min": 85.0}))

lines = []
for name, w, cons in rows:
    _, _, opt_c = exhaustive_optimal(p, w, ref, constraints=cons)
    s, ag, cfg, c, k = median_policy(train_seeds(p, w, ref, constraints=cons))
    pl = dict(zip(cfg["workflow"], cfg["placement"]))
    funcs = "+".join(cfg["selected"]) or "none"
    agg = f"{ABBR[pl['DCF']]}/{ABBR[pl['GMUF']]}"
    dl = 100 * (k["latency_ms"] / ref["latency_ms"] - 1)
    de = 100 * (k["energy"] / ref["energy"] - 1)
    gap = 100 * (c - opt_c) / abs(opt_c)
    lines.append(f"{name} & {funcs} & {agg} & {dl:+.0f}\\% & {de:+.0f}\\% & {k['privacy']:.0f} & {k['accuracy']:.1f} & {gap:.0f}\\% \\\\")
    print(f"{name:40s} {funcs:14s} agg {agg:6s} dL {dl:+5.1f}% dE {de:+5.1f}% P {k['privacy']:.1f} A {k['accuracy']:.1f} gap {gap:.1f}%")

tex = r"""\begin{table}[t]
\centering
\caption{Intent-driven workflows selected by the orchestrator (nominal network state). Changes are relative to Static FL ($P=%.0f$, $A=%.0f$). Aggregation: layer of DCF/GMUF (D: device, LE/RE: local/regional edge, C: cloud). Gap: joint-cost gap to Exhaustive-Optimal.}
\label{tab:intents}
\setlength{\tabcolsep}{2.5pt}
\footnotesize
\begin{tabular}{lccccccc}
\hline
Intent & LFaaS & Aggr. & $\Delta L$ & $\Delta E$ & $P$ & $A$ & Gap \\
\hline
""" % (ref["privacy"], ref["accuracy"]) + "\n".join(lines) + r"""
\hline
\end{tabular}
\end{table}
"""
open(os.path.join(OUT, "table_intents.tex"), "w").write(tex)
print(tex)
