"""
Reproduce every result, figure and table of the paper.

Usage
-----
  python run_all.py              # all steps (about 20-30 min on a laptop)
  python run_all.py e1 e4        # selected steps
From Jupyter: see run_all.ipynb (calls run_step for each step).

Steps
-----
  e1     main comparison under +/-8 % perturbation, ablation    -> results/e1_*.csv
  e3     end-to-end intent trace (latency-critical)             -> results/e3_trace.csv
  e6     dominant-weight sensitivity                            -> results/e6_weights.csv
  e7     hybrid intent latency-critical + high accuracy         -> results/e7_*.csv
  e4     runtime QoS loop (persistent, transient, late)         -> results/e4_*.csv
  e5     concurrent FL services (libraries + sweep)             -> results/e5_*.csv
  e8     FedAvg training sanity check of the accuracy proxy     -> results/e8_*.csv
         (DATASET=mnist for MNIST; downloads once)
  table  intent -> workflow -> KPI table                        -> results/table_intents.tex
  figs   paper figures                                          -> figures/*.pdf, *.png
"""
import os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
S = lambda name: os.path.join(ROOT, "scripts", name)
RES = os.path.join(ROOT, "results")

STEPS = {
    "e1":    [[S("e1_main_comparison.py")]],
    "e3":    [[S("e3_e6_e7.py"), "e3"]],
    "e6":    [[S("e3_e6_e7.py"), "e6"]],
    "e7":    [[S("e3_e6_e7.py"), "e7"]],
    "e4":    [[S("e4_qos_loop.py")]],
    "e5":    [[S("e5_multitenant.py"), "lib"], [S("e5_multitenant.py"), "sweep"]],
    "e8":    [[S("e8_fl_sanity.py")]],
    "table": [[S("make_table.py")]],
    "figs":  [[S("make_figures.py")]],
}
ORDER = ["e1", "e3", "e6", "e7", "e4", "e5", "e8", "table", "figs"]
APPENDED = {"e6": "e6_weights.csv", "e7": "e7_hybrid.csv"}   # written incrementally


def run_step(step, **env):
    """Run one step with the Python interpreter of the current kernel."""
    if step in APPENDED:
        f = os.path.join(RES, APPENDED[step])
        if os.path.exists(f):
            os.remove(f)
    e = dict(os.environ, **{k: str(v) for k, v in env.items()})
    t = time.time()
    for cmd in STEPS[step]:
        print(f"--- {step}: {' '.join(os.path.basename(c) for c in cmd)}", flush=True)
        r = subprocess.run([sys.executable] + cmd, env=e, cwd=ROOT, capture_output=True, text=True)
        print(r.stdout)
        if r.returncode != 0:
            print(r.stderr)
            raise RuntimeError(f"step {step} failed")
    print(f"--- {step} done in {time.time() - t:.0f} s\n", flush=True)


if __name__ == "__main__":
    for st in (sys.argv[1:] or ORDER):
        run_step(st)
