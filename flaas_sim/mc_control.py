"""
Tabular Monte Carlo control orchestrator.

Episode (one complete orchestration decision):
  Phase 1 - function selection: for each LFaaS function in fixed order
            (SLF, TLF, PrF, EMUF, CF, DIF) the agent chooses include / exclude.
            State = ("sel", step, bitmask of choices so far).
  Phase 2 - placement: for each function of the resulting workflow, in chain
            order, the agent chooses a layer among the allowed layers of that
            function (infeasible layers are masked).
            State = ("pl", bitmask of selected functions, position, layer of
            the previous function).
Reward: 0 for all intermediate steps; terminal reward -C(intent) (Eq. (1)).
Update: first-visit Monte Carlo, undiscounted; action values updated with
            step size max(alpha, 1/n) (sample average for the first visits,
            then a constant step so that early exploratory returns are
            gradually forgotten). Defaults: alpha = 0.1, 5000 episodes.
Exploration: epsilon-greedy, epsilon decays exponentially from 1.0 to 0.01
            over the episodes; untried actions are tried first.
Output: the better (lower penalized cost) of the greedy-policy rollout and
        the incumbent, i.e. the best configuration evaluated during training.
"""
import time
import numpy as np
from .model import LFAAS, build_workflow, evaluate, workflow_profile, _path_tables
from .orchestration import joint_cost


class MCControl:
    def __init__(self, p, intent_w, ref, episodes=5000, eps_start=1.0, eps_end=0.01,
                 seed=0, constraints=None, penalty=1.0, alpha=0.1, eps_schedule="exp"):
        self.p, self.w, self.ref = p, intent_w, ref
        self.episodes, self.eps_start, self.eps_end = episodes, eps_start, eps_end
        self.rng = np.random.default_rng(seed)
        self.constraints = constraints or {}
        self.penalty = penalty
        self.alpha, self.eps_schedule = alpha, eps_schedule
        self.Q, self.N = {}, {}
        self.tables = _path_tables(p)
        self._profiles = {}
        self.history = []   # cost of the configuration produced in each episode
        self.elite = {}     # best distinct configurations seen during training (candidate library)
        self.elite_k = 20

    # ------------------------------------------------------------ helpers
    def _actions(self, state):
        if state[0] == "sel":
            return [0, 1]
        _, mask, pos, _ = state
        wf = self._workflow(mask)
        return list(self.p["allowed_layers"][wf[pos]])

    def _workflow(self, mask):
        return build_workflow([f for i, f in enumerate(LFAAS) if mask >> i & 1])

    def _profile(self, mask):
        if mask not in self._profiles:
            wf = self._workflow(mask)
            self._profiles[mask] = (wf, workflow_profile(wf, self.p))
        return self._profiles[mask]

    def _choose(self, state, eps):
        acts = self._actions(state)
        if state not in self.Q:
            self.Q[state] = {a: 0.0 for a in acts}
            self.N[state] = {a: 0 for a in acts}
        untried = [a for a in acts if self.N[state][a] == 0]
        if untried and eps > 0:
            return untried[self.rng.integers(len(untried))]
        if self.rng.random() < eps:
            return acts[self.rng.integers(len(acts))]
        q = self.Q[state]
        best = max(q[a] for a in acts)
        ties = [a for a in acts if q[a] == best]
        return ties[self.rng.integers(len(ties))]

    def _cost(self, mask, placement):
        wf, prof = self._profile(mask)
        k = evaluate(wf, np.array(placement), self.p, tables=self.tables, profile=prof)
        c = joint_cost(k, self.w, self.ref)
        # Hard intent constraints: penalize violations (used for hybrid intents)
        viol = 0.0
        cs = self.constraints
        if "latency_max" in cs:  viol += max(0.0, k["latency_ms"] / cs["latency_max"] - 1)
        if "energy_max" in cs:   viol += max(0.0, k["energy"] / cs["energy_max"] - 1)
        if "privacy_min" in cs:  viol += max(0.0, 1 - k["privacy"] / cs["privacy_min"])
        if "accuracy_min" in cs: viol += max(0.0, 1 - k["accuracy"] / cs["accuracy_min"])
        return c + self.penalty * (viol > 0) + viol, k, c

    def _episode(self, eps):
        traj, mask = [], 0
        for i in range(len(LFAAS)):
            s = ("sel", i, mask)
            a = self._choose(s, eps)
            traj.append((s, a))
            mask |= (a << i)
        wf, _ = self._profile(mask)
        placement, prev = [], -1
        for pos in range(len(wf)):
            s = ("pl", mask, pos, prev)
            a = self._choose(s, eps)
            traj.append((s, a))
            placement.append(a); prev = a
        return traj, mask, placement

    # ------------------------------------------------------------ training
    def train(self):
        t0 = time.time()
        for e in range(self.episodes):
            frac = e / max(1, self.episodes - 1)
            if self.eps_schedule == "exp":
                eps = self.eps_start * (self.eps_end / self.eps_start) ** frac
            else:
                eps = self.eps_start + (self.eps_end - self.eps_start) * frac
            traj, mask, placement = self._episode(eps)
            total, _, c = self._cost(mask, placement)
            G = -total
            seen = set()
            for s, a in traj:              # first-visit, undiscounted
                if (s, a) in seen:
                    continue
                seen.add((s, a))
                self.N[s][a] += 1
                step = (1.0 / self.N[s][a]) if self.alpha is None else max(self.alpha, 1.0 / self.N[s][a])
                self.Q[s][a] += step * (G - self.Q[s][a])
            self.history.append(c)
            key = (mask, tuple(placement))
            if key not in self.elite:
                self.elite[key] = total
                if len(self.elite) > self.elite_k:
                    del self.elite[max(self.elite, key=self.elite.get)]
        self.train_time = time.time() - t0
        return self

    def greedy(self):
        """Roll out the greedy policy; returns a configuration dict."""
        traj, mask, placement = self._episode(eps=0.0)
        wf, _ = self._profile(mask)
        return {"selected": tuple(sorted(f for i, f in enumerate(LFAAS) if mask >> i & 1)),
                "workflow": wf, "placement": np.array(placement, dtype=int)}

    def policy(self):
        """Orchestrator output: better of greedy rollout and training incumbent."""
        g = self.greedy()
        cands = [g] + self.candidates()[:1]
        def pen(c):
            mask = sum(1 << LFAAS.index(f) for f in c["selected"])
            return self._cost(mask, list(c["placement"]))[0]
        return min(cands, key=pen)

    def candidates(self):
        """Elite configurations found during training, best first."""
        out = []
        for (mask, pl), c in sorted(self.elite.items(), key=lambda kv: kv[1]):
            wf, _ = self._profile(mask)
            out.append({"selected": tuple(sorted(f for i, f in enumerate(LFAAS) if mask >> i & 1)),
                        "workflow": wf, "placement": np.array(pl, dtype=int)})
        return out

    def table_size(self):
        return sum(len(v) for v in self.Q.values())


def train_seeds(p, intent_w, ref, seeds=range(8), **kw):
    """Train one policy per seed; return list of (seed, agent, config, cost)."""
    out = []
    for s in seeds:
        ag = MCControl(p, intent_w, ref, seed=s, **kw).train()
        cfg = ag.policy()
        wf, prof = ag._profile(sum(1 << LFAAS.index(f) for f in cfg["selected"]))
        k = evaluate(wf, cfg["placement"], p, tables=ag.tables, profile=prof)
        out.append((s, ag, cfg, float(joint_cost(k, intent_w, ref)), k))
    return out


def median_policy(results):
    """Pick the median-cost policy among seeds (as in the paper)."""
    order = sorted(results, key=lambda r: r[3])
    return order[(len(order) - 1) // 2]
