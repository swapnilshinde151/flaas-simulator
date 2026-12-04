"""
Cost function (Eq. (1)), parameter perturbation, baseline orchestrators
and the Exhaustive-Optimal reference.
"""
import copy
import numpy as np
from .model import (build_workflow, evaluate, feasible_placements, all_subsets,
                    _path_tables, workflow_profile, CORE)
from .params import D, LE, RE, CL

# ---------------------------------------------------------------- cost
def joint_cost(kpi, intent_w, ref):
    """
    Eq. (1):  C = wL L/Lref + wE E/Eref - wP P/100 - wA A/100,
    with Lref, Eref the latency and energy of Static FL.
    Works on scalars or arrays.
    """
    return (intent_w["wL"] * kpi["latency_ms"] / ref["latency_ms"]
            + intent_w["wE"] * kpi["energy"] / ref["energy"]
            - intent_w["wP"] * kpi["privacy"] / 100.0
            - intent_w["wA"] * kpi["accuracy"] / 100.0)


# ---------------------------------------------------------------- configurations
def make_config(selected, placement_by_fn):
    """A configuration = selected LFaaS set + layer of every workflow function."""
    wf = build_workflow(selected)
    return {"selected": tuple(sorted(selected)), "workflow": wf,
            "placement": np.array([placement_by_fn[f] for f in wf], dtype=int)}


def evaluate_config(cfg, p):
    return evaluate(cfg["workflow"], cfg["placement"], p)


def is_feasible(cfg, p):
    return all(l in p["allowed_layers"][f] for f, l in zip(cfg["workflow"], cfg["placement"]))


# ---------------------------------------------------------------- baselines
STATIC_PLACEMENT = {"DAF": D, "DPrF": D, "DLF": D, "DPsF": D,
                    "DCF": CL, "GMUF": CL, "MIF": CL}


def static_fl():
    """Conventional FL: local stages on device, collection/aggregation/inference in Cloud."""
    return make_config((), STATIC_PLACEMENT)


def cloud_only():
    """Only data acquisition on device; everything else in the Cloud."""
    return make_config((), {f: (D if f == "DAF" else CL) for f in CORE})


def edge_based(p):
    """Only data acquisition on device; everything else at the closest allowed edge layer."""
    pl = {}
    for f in CORE:
        if f == "DAF":
            pl[f] = D
        else:
            pl[f] = min(l for l in p["allowed_layers"][f] if l >= LE)
    return make_config((), pl)


RULES = {
    # Fixed per-intent rules, mirroring the qualitative design guidelines of Section II-D
    "Latency-Critical": (("EMUF", "DIF"),
                         {"DAF": D, "DPrF": D, "DLF": D, "DPsF": D, "DCF": LE,
                          "EMUF": LE, "GMUF": RE, "MIF": RE, "DIF": LE}),
    "Privacy-Aware": (("PrF",),
                      {"DAF": D, "DPrF": D, "DLF": D, "PrF": D, "DPsF": D,
                       "DCF": LE, "GMUF": RE, "MIF": RE}),
    "Energy-Constrained": (("CF",),
                           {"DAF": D, "DPrF": D, "DLF": D, "CF": D, "DPsF": D,
                            "DCF": LE, "GMUF": RE, "MIF": RE}),
}


def rule_based(intent_name):
    sel, pl = RULES[intent_name]
    return make_config(sel, pl)


def random_configs(p, n, rng):
    """n random feasible configurations (uniform subset, uniform allowed layer per function)."""
    subsets = all_subsets()
    cfgs = []
    for _ in range(n):
        s = subsets[rng.integers(len(subsets))]
        wf = build_workflow(s)
        pl = {f: int(rng.choice(p["allowed_layers"][f])) for f in wf}
        cfgs.append(make_config(s, pl))
    return cfgs


# ---------------------------------------------------------------- exhaustive optimum
def exhaustive_optimal(p, intent_w, ref, constraints=None):
    """
    Enumerate every feasible (LFaaS subset, placement) and return the
    minimum-cost configuration. Exact optimum over the defined design space.

    constraints: optional dict of hard limits, e.g.
        {"latency_max": ..., "energy_max": ..., "privacy_min": ..., "accuracy_min": ...}
    Returns (config, kpi, cost) or (None, None, None) if no configuration is feasible.
    """
    tables = _path_tables(p)
    best = (None, None, np.inf)
    for s in all_subsets():
        wf = build_workflow(s)
        prof = workflow_profile(wf, p)
        P = feasible_placements(wf, p)
        k = evaluate(wf, P, p, tables=tables, profile=prof)
        c = joint_cost(k, intent_w, ref)
        if constraints:
            ok = np.ones(len(P), dtype=bool)
            if "latency_max" in constraints:  ok &= k["latency_ms"] <= constraints["latency_max"]
            if "energy_max" in constraints:   ok &= k["energy"] <= constraints["energy_max"]
            if "privacy_min" in constraints:  ok &= k["privacy"] >= constraints["privacy_min"]
            if "accuracy_min" in constraints: ok &= k["accuracy"] >= constraints["accuracy_min"]
            c = np.where(ok, c, np.inf)
        i = int(np.argmin(c))
        if c[i] < best[2]:
            cfg = {"selected": tuple(sorted(s)), "workflow": wf, "placement": P[i].copy()}
            best = (cfg, {kk: float(v[i]) for kk, v in k.items()}, float(c[i]))
    return best


# ---------------------------------------------------------------- perturbation
PERTURBED_KEYS = ["compute_score", "comp_energy_coeff", "link_delay_ms",
                  "link_bw_mbps", "link_tx_energy_per_mb"]


def perturb(p, rng, level=None):
    """Return a copy of p with network/compute parameters perturbed uniformly by +/- level."""
    level = p["perturbation"] if level is None else level
    q = copy.deepcopy(p)
    for key in PERTURBED_KEYS:
        v = np.asarray(q[key], dtype=float)
        q[key] = list(v * rng.uniform(1 - level, 1 + level, size=v.shape))
    return q


# ---------------------------------------------------------------- ablation variants
def inherited_placement(selected, p):
    """
    Static placement for core functions; each selected LFaaS function inherits
    the layer of its predecessor in the chain if allowed, otherwise the
    closest allowed layer (used by the Selection-Only ablation).
    """
    wf = build_workflow(selected)
    pl, prev = {}, None
    for f in wf:
        if f in STATIC_PLACEMENT:
            pl[f] = STATIC_PLACEMENT[f]
        else:
            allowed = p["allowed_layers"][f]
            pl[f] = prev if prev in allowed else min(allowed, key=lambda l: abs(l - prev))
        prev = pl[f]
    return make_config(selected, pl)


def selection_only(p, intent_w, ref):
    """Best LFaaS selection when placement follows the inherited static rule."""
    best = (None, np.inf)
    for s in all_subsets():
        cfg = inherited_placement(s, p)
        c = float(joint_cost(evaluate_config(cfg, p), intent_w, ref))
        if c < best[1]:
            best = (cfg, c)
    return best[0]


def placement_only(p, intent_w, ref):
    """Best placement of the core workflow without any LFaaS function."""
    wf = build_workflow(())
    P = feasible_placements(wf, p)
    k = evaluate(wf, P, p)
    i = int(np.argmin(joint_cost(k, intent_w, ref)))
    return {"selected": (), "workflow": wf, "placement": P[i].copy()}


# ---------------------------------------------------------------- full enumeration (for traces and fronts)
def enumerate_all(p):
    """Evaluate every feasible configuration; returns a DataFrame-ready dict of arrays."""
    tables = _path_tables(p)
    cols = {"subset": [], "idx": [], "latency_ms": [], "energy": [], "privacy": [], "accuracy": [], "comm_mb": []}
    store = {}
    for s in all_subsets():
        wf = build_workflow(s)
        P = feasible_placements(wf, p)
        k = evaluate(wf, P, p, tables=tables, profile=workflow_profile(wf, p))
        store[tuple(sorted(s))] = (wf, P)
        n = len(P)
        cols["subset"] += ["+".join(sorted(s)) or "-"] * n
        cols["idx"] += list(range(n))
        for key in ["latency_ms", "energy", "privacy", "accuracy", "comm_mb"]:
            cols[key] += list(k[key])
    return cols, store
