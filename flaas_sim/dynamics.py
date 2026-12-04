"""
Round-by-round execution with a QoS feedback loop (runtime reconfiguration).

Each FL round t runs the deployed configuration on the network state of that
round: nominal parameters with small random fluctuations (+/- noise) plus an
optional disturbance. At the end of each round (an aggregation checkpoint)
the controller may decide a reconfiguration, which takes effect at the next
round and is charged a switching cost in that round.

Controllers
-----------
none   : no adaptation.
naive  : re-solve immediately after any round with an SLA violation and
         switch whenever the decision engine returns a different configuration.
event  : the proposed event-driven loop:
         (1) persistent violation: all of the last W rounds violate the SLA;
         (2) minimum holding time H rounds since the last switch (hysteresis);
         (3) re-solve on the monitored state;
         (4) cost-aware trigger: switch only if the new configuration meets the
             SLA on the monitored state and the predicted latency saving over
             the remaining rounds exceeds the switching cost.
         If no configuration meets the SLA, the intent is reported infeasible.

Switching cost: every function that is added or moved is instantiated
(inst_ms) and receives the current model state (global-model size) from its
previous layer, or from the Cloud repository if newly added.
"""
import numpy as np
from .model import build_workflow, _path_tables
from .orchestration import evaluate_config, perturb, exhaustive_optimal, make_config
from .mc_control import MCControl


def switching_cost(old, new, p, inst_ms=500.0):
    """Latency [ms] and energy of reconfiguring from config `old` to `new`."""
    delay, invbw, tx, _ = _path_tables(p)
    old_pl = dict(zip(old["workflow"], old["placement"]))
    lat = en = 0.0
    n_moved = 0
    state_mb = p["core"]["GMUF"]["out_mb"]
    for f, l in zip(new["workflow"], new["placement"]):
        src = old_pl.get(f, 3)          # newly added functions are fetched from the Cloud
        if f in old_pl and old_pl[f] == l:
            continue
        n_moved += 1
        lat += inst_ms + (delay[src, l] if src != l else 0) + 8000 * state_mb * invbw[src, l]
        en += state_mb * tx[src, l]
    return lat, en, n_moved


class DecisionEngine:
    """Re-solves the orchestration problem on a monitored network state."""

    def __init__(self, intent_w, ref, constraints, mode="mc", seed=0, episodes=1500):
        self.w, self.ref, self.cons = intent_w, ref, constraints
        self.mode, self.seed, self.episodes = mode, seed, episodes

    def solve(self, q):
        cfg, k, c = exhaustive_optimal(q, self.w, self.ref, constraints=self.cons)
        feasible = cfg is not None
        if self.mode == "exhaustive" or not feasible:
            return cfg, feasible
        ag = MCControl(q, self.w, self.ref, seed=self.seed, episodes=self.episodes,
                       constraints=self.cons).train()
        mc_cfg = ag.policy()
        kk = evaluate_config(mc_cfg, q)
        ok = kk["latency_ms"] <= self.cons.get("latency_max", np.inf)
        # Keep the learned decision if it meets the SLA, otherwise fall back to the verified optimum
        return (mc_cfg if ok else cfg), feasible


def run_scenario(p, initial_cfg, sla_ms, disturbance, controller, engine,
                 rounds=100, noise=0.02, W=3, H=10, inst_ms=500.0, seed=0):
    """
    disturbance: function (round, params) -> params
    Returns a list of per-round dict records.
    """
    rng = np.random.default_rng(seed)
    cfg, pending, last_switch = initial_cfg, None, -10**9
    viol_hist, recs = [], []
    for t in range(rounds):
        q = disturbance(t, perturb(p, rng, level=noise))
        event, sw_lat, sw_en, n_moved = "", 0.0, 0.0, 0
        if pending is not None:                     # apply decision at the checkpoint
            sw_lat, sw_en, n_moved = switching_cost(cfg, pending, q, inst_ms)
            cfg, pending, last_switch, event = pending, None, t, "switch"
        k = evaluate_config(cfg, q)
        lat = k["latency_ms"] + sw_lat
        viol = k["latency_ms"] > sla_ms
        viol_hist.append(viol)
        # ---------------- controller decision at the end of round t
        if controller == "naive" and viol:
            new, feas = engine.solve(q)
            if feas and not _same(new, cfg):
                pending = new
                event = (event + ";decide").strip(";")
        elif controller == "event":
            persistent = len(viol_hist) >= W and all(viol_hist[-W:])
            if persistent and (t - last_switch) >= H:
                event = (event + ";detect").strip(";")
                new, feas = engine.solve(q)
                if not feas:
                    event += ";infeasible"
                elif not _same(new, cfg):
                    k_new = evaluate_config(new, q)
                    s_lat, _, _ = switching_cost(cfg, new, q, inst_ms)
                    remaining = rounds - t - 1
                    saving = (k["latency_ms"] - k_new["latency_ms"]) * remaining
                    if k_new["latency_ms"] <= sla_ms and saving > s_lat:
                        pending = new
                        event += ";decide"
                    else:
                        event += ";declined"
        recs.append(dict(round=t, latency_ms=lat, kpi_latency_ms=k["latency_ms"], energy=k["energy"] + sw_en,
                         privacy=k["privacy"], accuracy=k["accuracy"], violation=viol,
                         switch_latency_ms=sw_lat, n_moved=n_moved, event=event,
                         config="+".join(cfg["selected"]) or "-",
                         placement=",".join(f"{f}:{l}" for f, l in zip(cfg["workflow"], cfg["placement"]))))
    return recs


def _same(a, b):
    return a["selected"] == b["selected"] and list(a["placement"]) == list(b["placement"])
