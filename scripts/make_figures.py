"""
Paper figures from the result files (run the experiment scripts first).

fig_main_comparison : E1, dominant KPI of each intent normalized to Static FL
fig_qos_trace       : E4 scenario S1, per-round latency for the three controllers
fig_multitenant     : E5, SLA violations and request rejection vs number of services
Outputs: figures/*.pdf and figures/*.png (single IEEE column, 3.5 in wide)
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

# Categorical palette (fixed order, validated for CVD separation); hatches add a
# second encoding for grayscale print.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- E1
def fig_main_comparison():
    d = pd.read_csv(os.path.join(RES, "e1_samples.csv"))
    d["exposure"] = 100 - d.privacy
    kpi = {"Latency-Critical": ("latency_ms", "latency"),
           "Privacy-Aware": ("exposure", "privacy loss"),
           "Energy-Constrained": ("energy", "energy")}
    methods = ["Cloud-Only", "Edge-Based", "Rule-Based", "MC Control", "Exhaustive-Optimal"]
    hatches = ["////", "\\\\\\\\", "....", "", "xxxx"]
    st = d[d.method == "Static FL"].set_index(["intent", "sample"])
    fig, ax = plt.subplots(figsize=(3.5, 2.25))
    x = np.arange(len(kpi)); bw = 0.15
    for j, m in enumerate(methods):
        means, lo, hi = [], [], []
        for intent, (col, _) in kpi.items():
            g = d[(d.intent == intent) & (d.method == m)].set_index(["intent", "sample"])
            r = g[col] / st.loc[g.index, col]
            means.append(r.mean()); lo.append(r.quantile(0.025)); hi.append(r.quantile(0.975))
        means, lo, hi = map(np.array, (means, lo, hi))
        xs = x + (j - 2) * bw
        ax.bar(xs, means, bw * 0.88, color=C[j], hatch=hatches[j], edgecolor="white",
               linewidth=0.4, label=m, zorder=3)
        ax.errorbar(xs, means, yerr=[np.clip(means - lo, 0, None), np.clip(hi - means, 0, None)], fmt="none", ecolor=INK,
                    elinewidth=0.6, capsize=1.2, zorder=4)
        if m == "MC Control":
            for xi, v in zip(xs, means):
                ax.text(xi, v * 1.06, f"{v:.2f}", ha="center", va="bottom", fontsize=6,
                        color=INK, zorder=5)
    ax.axhline(1.0, color=INK, lw=0.8, ls="--", zorder=2)
    ax.text(2.48, 1.04, "Static FL", ha="right", va="bottom", fontsize=6.5, color=INK)
    ax.set_yscale("log"); ax.set_ylim(0.25, 2.6)
    ax.set_yticks([0.25, 0.5, 1, 2]); ax.set_yticklabels(["0.25", "0.5", "1", "2"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i.replace('-', '-' + chr(10), 1)}\n({v[1]})" for i, v in kpi.items()])
    ax.set_ylabel("Dominant KPI / Static FL\n(lower is better)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.28), frameon=False,
              handlelength=1.4, columnspacing=0.8)
    save(fig, "fig_main_comparison")


# ---------------------------------------------------------------- E4
def fig_qos_trace():
    R = pd.read_csv(os.path.join(RES, "e4_rounds.csv"))
    R = R[R.scenario == "S1 persistent"]
    from flaas_sim.params import get_params
    from flaas_sim.orchestration import static_fl, evaluate_config
    SLA_MS = 0.67 * evaluate_config(static_fl(), get_params())["latency_ms"]   # as in e4_qos_loop.py
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    ax.axvspan(30, 99, color="#f3f3f3", zorder=0, lw=0)
    ax.text(97, 4.5, "Regional Edge overloaded (round 30 on)", fontsize=6.5, color=INK2, ha="right", va="bottom")
    style = {"none": ("No adaptation", C[1], "-", 1.0),
             "naive": ("Naive switching", C[3], "-", 1.0),
             "event": ("Event-driven QoS loop", C[0], "-", 1.6)}
    for ctrl, (lab, col, ls, lw) in style.items():
        g = R[R.controller == ctrl]
        ax.plot(g["round"], g.latency_ms / 1000, color=col, ls=ls, lw=lw, label=lab, zorder=3)
    ev = R[(R.controller == "event")]
    offs = {"detect": (10, 6.05), "switch": (10, 6.45)}
    for _, r in ev[ev.event.str.contains("detect|switch", na=False)].iterrows():
        tag = "switch (incl. overhead)" if "switch" in r.event else "violation detected"
        key = "switch" if "switch" in r.event else "detect"
        ax.annotate(tag, (r["round"], r.latency_ms / 1000), xytext=(r["round"] + offs[key][0], offs[key][1]),
                    fontsize=6, color=INK, va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
    ax.axhline(SLA_MS / 1000, color=INK, lw=0.8, ls="--", zorder=2)
    ax.text(1, SLA_MS / 1000 + 0.05, "SLA", fontsize=6.5, color=INK, va="bottom")
    ax.set_xlim(0, 99); ax.set_ylim(4.4, 7.3)
    ax.set_xlabel("FL round"); ax.set_ylabel("Round latency [s]")
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2), frameon=False,
              handlelength=1.4, columnspacing=0.8)
    save(fig, "fig_qos_trace")


# ---------------------------------------------------------------- E5
def fig_multitenant():
    S = pd.read_csv(os.path.join(RES, "e5_summary.csv"))
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    def g(m): return S[S.method == m].sort_values("N")
    ind, ac = g("independent"), g("proposed+AC")
    ax.plot(ind.N, 100 * (1 - ind.sla_ratio), color=C[1], marker="s", ms=3.5, lw=1.2,
            label="Independent: SLA violations")
    ax.plot(ac.N, 100 * (1 - ac.sla_ratio), color=C[0], marker="o", ms=3.5, lw=1.6,
            label="Proposed + admission: SLA violations")
    ax.plot(ac.N, 100 * (1 - ac.admitted), color=C[0], marker="o", ms=3.5, lw=1.0, ls="--",
            mfc="white", label="Proposed + admission: rejected requests")
    ax.set_xlabel("Number of concurrent FL services"); ax.set_ylabel("Share [%]")
    ax.set_ylim(-3, 70); ax.set_xticks(sorted(S.N.unique()))
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.legend(loc="upper left", frameon=False, handlelength=1.8, fontsize=6.5)
    save(fig, "fig_multitenant")


if __name__ == "__main__":
    fig_main_comparison(); fig_qos_trace(); fig_multitenant()
    print("Figures written to", FIG)
