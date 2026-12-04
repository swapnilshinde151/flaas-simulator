"""
Concurrent FL services (multi-tenancy) sharing finite edge resources.

Shared-resource model (per FL round)
------------------------------------
- Local Edge and Regional Edge have finite compute capacity cap[l]
  (compute-demand units per round). If the total demand placed at layer l by
  all tenants exceeds cap[l], its compute score is scaled by cap[l]/load[l]
  (processor sharing). Device (per-tenant devices) and Cloud are not shared.
- The Local-Regional and Regional-Cloud links are shared: their bandwidth is
  divided equally among the tenants whose workflow crosses them. A workflow
  crosses link k if any of its functions is placed above layer k. The
  device access link is per tenant.

Orchestration approaches
------------------------
static      : every tenant runs Static FL.
independent : every tenant deploys its single-tenant optimum, ignoring others.
proposed    : per-intent candidate libraries learned offline by MC control
              (best distinct configurations found during training, plus
              Static FL), and an online contention-aware assignment: tenants
              are processed in priority order (latency-critical first) and each
              picks the candidate with the lowest cost under the loads of the
              tenants already placed; then best-response passes until no tenant
              changes (max 5 passes). Complexity O(N * K * passes) evaluations.
joint_lib   : exhaustive search over the product of the candidate libraries
              (K^N combinations), used as a reference for small N only.
"""
import copy, itertools
import numpy as np
from .model import evaluate
from .orchestration import evaluate_config, joint_cost

SHARED_LAYERS = (1, 2)
SHARED_LINKS = (1, 2)


def contended_params(p, configs, cap):
    """Return one parameter set per tenant reflecting the shared loads."""
    load = {l: 0.0 for l in SHARED_LAYERS}
    users = {k: 0 for k in SHARED_LINKS}
    for cfg in configs:
        from .model import workflow_profile
        prof = workflow_profile(cfg["workflow"], p)
        for c, l in zip(prof["compute"], cfg["placement"]):
            if l in load:
                load[l] += c
        top = int(max(cfg["placement"]))
        for k in SHARED_LINKS:
            if top > k:
                users[k] += 1
    q = copy.deepcopy(p)
    for l in SHARED_LAYERS:
        if load[l] > cap[l]:
            q["compute_score"][l] *= cap[l] / load[l]
    for k in SHARED_LINKS:
        if users[k] > 1:
            q["link_bw_mbps"][k] /= users[k]
    return q, load, users


def evaluate_tenants(p, tenants, configs, cap, ref):
    """KPIs and cost of every tenant under contention. tenants: list of (intent_name, w)."""
    q, load, users = contended_params(p, configs, cap)
    out = []
    for (name, w), cfg in zip(tenants, configs):
        k = evaluate_config(cfg, q)
        out.append(dict(intent=name, cost=float(joint_cost(k, w, ref)), **k))
    return out, load


def sla_met(rec, sla):
    s = sla[rec["intent"]]
    return all([rec["latency_ms"] <= s.get("latency_max", np.inf),
                rec["energy"] <= s.get("energy_max", np.inf),
                rec["privacy"] >= s.get("privacy_min", -np.inf)])


PRIORITY = {"Latency-Critical": 0, "Privacy-Aware": 1, "Energy-Constrained": 2}


def greedy_assign(p, tenants, libraries, cap, ref, sla, max_pass=5):
    """Contention-aware assignment over per-intent candidate libraries."""
    order = sorted(range(len(tenants)), key=lambda i: PRIORITY[tenants[i][0]])
    chosen = [None] * len(tenants)
    n_eval = 0

    def score(i, cand, current):
        nonlocal n_eval
        cfgs = [c for c in current if c is not None]
        idx = [j for j, c in enumerate(current) if c is not None]
        trial = cfgs + [cand]
        ten = [tenants[j] for j in idx] + [tenants[i]]
        recs, _ = evaluate_tenants(p, ten, trial, cap, ref)
        n_eval += 1
        r = recs[-1]
        # own cost, with a large penalty if the own SLA is missed,
        # plus the SLA violations caused to tenants already placed
        harm = sum(1 for rr in recs[:-1] if not sla_met(rr, sla))
        return r["cost"] + 10.0 * (not sla_met(r, sla)) + 10.0 * harm

    for i in order:                                   # initial greedy pass
        best = min(libraries[tenants[i][0]], key=lambda c: score(i, c, chosen))
        chosen[i] = best
    for _ in range(max_pass):                         # best-response passes
        changed = False
        for i in order:
            others = [c if j != i else None for j, c in enumerate(chosen)]
            best = min(libraries[tenants[i][0]], key=lambda c: score(i, c, others))
            if best is not chosen[i]:
                chosen[i] = best; changed = True
        if not changed:
            break
    return chosen, n_eval


def joint_library_search(p, tenants, libraries, cap, ref, sla):
    """Exhaustive search over the product of candidate libraries (small N only)."""
    best, best_val = None, np.inf
    for combo in itertools.product(*[libraries[t[0]] for t in tenants]):
        recs, _ = evaluate_tenants(p, tenants, list(combo), cap, ref)
        val = sum(r["cost"] + 10.0 * (not sla_met(r, sla)) for r in recs)
        if val < best_val:
            best, best_val = list(combo), val
    return best


def jain(x):
    x = np.asarray(x, dtype=float)
    return float(x.sum() ** 2 / (len(x) * (x ** 2).sum())) if (x ** 2).sum() > 0 else 1.0


def admission_control(p, tenants, libraries, cap, ref, sla):
    """
    Admit tenants in arrival order. A tenant is admitted only if a
    contention-aware assignment exists in which all admitted tenants
    (including the new one) meet their SLAs; otherwise the request is
    rejected and reported back as unsatisfiable under current load.
    Returns (configs of admitted tenants, admitted flags).
    """
    admitted, cfgs = [], []
    for i in range(len(tenants)):
        trial = [tenants[j] for j in admitted] + [tenants[i]]
        ch, _ = greedy_assign(p, trial, libraries, cap, ref, sla)
        recs, _ = evaluate_tenants(p, trial, ch, cap, ref)
        if all(sla_met(r, sla) for r in recs):
            admitted.append(i); cfgs = ch
    flags = [i in admitted for i in range(len(tenants))]
    return cfgs, flags
