# FLaaS simulator

Analytical simulator for the article *"Federated Learning as a Service with Learning Functions as a Service (LFaaS)"* (IEEE Communications Magazine, revision R1). It reproduces every figure, table and number of the evaluation section.

All quantities are **normalized, illustrative values**. Results describe relative trade-offs under the assumed model, not hardware-calibrated performance.

## Quick start (Anaconda)

```bash
conda env create -f environment.yml
conda activate flaas-sim
jupyter notebook run_all.ipynb        # then: Kernel -> Restart & Run All
```

or from a terminal: `python run_all.py` (all steps) or `python run_all.py e1 figs` (selected steps). A full run takes about 20–30 minutes on a laptop. All random seeds are fixed, so reruns give identical results.

Developed and tested with Python 3.13, NumPy 2.5, pandas 3.0, Matplotlib 3.11 and scikit-learn 1.9.

## Repository layout

| Path | Content |
|---|---|
| `flaas_sim/params.py` | All parameters (single source of truth) |
| `flaas_sim/model.py` | Workflow construction and vectorized KPI evaluation |
| `flaas_sim/orchestration.py` | Cost function, baselines, Exhaustive-Optimal, perturbation, ablations |
| `flaas_sim/mc_control.py` | Tabular Monte Carlo control orchestrator |
| `flaas_sim/dynamics.py` | Round-by-round execution and QoS feedback loop |
| `flaas_sim/multitenant.py` | Shared-capacity model, contention-aware assignment, admission control |
| `flaas_sim/fl_sanity.py` | FedAvg training used to check the accuracy proxy |
| `scripts/` | One script per experiment, plus table and figure generation |
| `results/`, `figures/` | Outputs (the versions used in the paper are included) |

## Model specification

### Topology

Four layers in a chain, one node each: Device (D), Local Edge (LE), Regional Edge (RE), Cloud (C). A transfer between two layers crosses every link in between.

| Layer | Compute score | Energy / compute unit | Privacy exposure |
|---|---|---|---|
| Device | 1 | 2.20 | 0.10 |
| Local Edge | 8 | 0.60 | 0.25 |
| Regional Edge | 25 | 0.35 | 0.45 |
| Cloud | 100 | 0.20 | 0.70 |

| Link | Delay [ms] | Bandwidth [Mbit/s] | Tx energy / MB |
|---|---|---|---|
| D–LE | 5 | 20 | 1.00 |
| LE–RE | 12 | 200 | 0.35 |
| RE–C | 35 | 1000 | 0.10 |

### Workflow

One representative chain per FL round, with the selected LFaaS functions inserted at fixed positions:

`DAF → DPrF → [TLF] → DLF → [SLF] → [PrF] → [CF] → DPsF → DCF → [EMUF] → GMUF → MIF → [DIF]`

After GMUF, the global model is sent back to DLF (round closure).

| Function | Compute demand | Output size [MB] | Allowed layers |
|---|---|---|---|
| DAF (data acquisition) | 1 | 30 (raw) | D |
| DPrF (pre-processing) | 2 | 20 (features) | any |
| DLF (local training) | 10 | 12 (update) | any |
| DPsF (post-processing) | 2 | 8 (update) | any |
| DCF (collection) | 3 | 10 (update) | LE, RE, C |
| GMUF (global aggregation) | 12 | 6 (model) | RE, C |
| MIF (inference) | 4 | 4 | RE, C |
| SLF (split learning) | 6 | 8 | LE, RE |
| TLF (transfer learning) | 4 | 5 | any |
| PrF (privacy) | 3 | 0.5 (key exchange) | D, LE |
| EMUF (edge model update) | 3 | 8 | LE, RE |
| CF (compression) | 2 | 3 | D, LE |
| DIF (distributed inference) | 5 | 4 | D, LE |

The mandatory constraints from the paper are that data acquisition stays on the device and aggregation never runs on the device. In addition, global aggregation and model serving span all sites and therefore run at the Regional Edge or in the Cloud. With these allowed layers the design space contains **933,120** configurations (64 LFaaS subsets × their placements).

LFaaS function effects:

- **SLF** executes 60 % of the DLF compute at its own layer. DLF then sends 8 MB of activations instead of the full update.
- **TLF** reduces DLF compute by 30 % and downloads a 5 MB source model from the Cloud. Accuracy +1.0 (assumed, not validated).
- **PrF** reduces the exposure of all downstream update data to 20 %, exchanges 0.5 MB of key material with the DCF layer, and costs 1.5 accuracy points.
- **CF** scales all downstream update sizes to 25 % (8-bit quantization) and costs 0.2 accuracy points.
- **EMUF** pre-aggregates at its layer, sends an 8 MB partial aggregate (scaled by CF) to GMUF, and takes over 3 compute units from GMUF.
- **DIF** serves the 5 inference requests per round (0.4 MB each) from its own layer instead of the MIF layer, and receives the 4 MB deployed model from MIF.

### KPIs per round

- **Latency** *L* [ms]: Σ 10 · demand / compute score + Σ over crossed links (delay + 8000 · MB / bandwidth).
- **Energy** *E*: Σ energy coefficient · demand + Σ over crossed links Tx energy · MB.
- **Privacy score** *P* = 100 · (1 − *X* / *X*max), with cumulative exposure *X* = Σ over functions *s*(input data type) · π · *e*(layer). Here *s* is the data sensitivity (raw 1.0, features 0.7, activations 0.6, update 0.5, model 0.1, inference 0.1), π = 0.2 for update data processed after PrF and 1 otherwise, *e* is the layer exposure above, and *X*max is the largest exposure of any candidate configuration (a common reference, so that scores are comparable across workflows and lie in [0, 100]).
- **Accuracy proxy** *A* = 85 + Σ accuracy changes of the selected LFaaS functions.

### Cost (Eq. 1 of the paper)

*C* = *w*L · *L*/*L*ref + *w*E · *E*/*E*ref − *w*P · *P*/100 − *w*A · *A*/100, where *L*ref and *E*ref are the latency and energy of Static FL.

| Intent | *w*L | *w*E | *w*P | *w*A |
|---|---|---|---|---|
| Latency-Critical | 0.60 | 0.15 | 0.10 | 0.15 |
| Privacy-Aware | 0.15 | 0.15 | 0.60 | 0.10 |
| Energy-Constrained | 0.20 | 0.55 | 0.10 | 0.15 |

Hard intent constraints (e.g., *L* ≤ *L*max, *A* ≥ *A*min) remove configurations from the feasible set.

### Orchestrators

- **Static FL**: DAF to DPsF on the device; DCF, GMUF and MIF in the Cloud; no LFaaS.
- **Cloud-Only**: only DAF on the device. **Edge-Based**: only DAF on the device, everything else at the lowest allowed edge layer.
- **Random**: random LFaaS subset and random allowed layers (50 configurations, averaged).
- **Rule-Based**: a fixed function set and placement per intent (`RULES` in `orchestration.py`).
- **Exhaustive-Optimal**: enumerates all 933,120 configurations. This is the exact optimum over the design space (about 1.5 s per intent).
- **MC Control** (the proposed orchestrator), tabular Monte Carlo control:
  - *Episode*: include/exclude each LFaaS function in a fixed order, then place each workflow function in chain order. Infeasible layers are masked.
  - *State*: (selection step, choices so far) in the selection phase; (selected set, position, layer of the previous function) in the placement phase.
  - *Reward*: −*C* at the end of the episode (plus a penalty for violated hard constraints).
  - *Updates*: first-visit, undiscounted, step size max(0.1, 1/*n*).
  - *Exploration*: ε-greedy with ε decaying exponentially from 1.0 to 0.01 over 5000 episodes.
  - *Output*: the better of the greedy-policy rollout and the best configuration evaluated during training. 8 seeds; the median-cost policy is reported.
- **Ablations**: Selection-Only (best LFaaS subset; new functions inherit the static placement) and Placement-Only (best placement without LFaaS).

### Robustness

Compute scores, energy coefficients, link delays, bandwidths and Tx energies are perturbed uniformly by ±8 % (200 samples). Configurations are decided on the nominal state, and results report means with 95 % intervals.

### Runtime QoS loop (E4)

Each round runs on the nominal state with ±2 % fluctuation plus an optional disturbance (Regional Edge compute drops to 1 %). The event-driven controller:

1. detects a persistent violation: all of the last *W* = 3 rounds violate the SLA;
2. waits for a minimum holding time of *H* = 10 rounds since the last switch;
3. re-solves on the monitored state;
4. switches at the next aggregation checkpoint, but only if the new configuration meets the SLA and the predicted saving over the remaining rounds exceeds the switching cost.

The switching cost for each added or moved function is 500 ms instantiation plus migration of the 6 MB model state. The naive controller re-solves and switches after any violation.

### Concurrent services (E5)

- **Shared resources:** Local and Regional Edge have finite compute capacity (12 and 40 units per round), shared by processor sharing. The LE–RE and RE–C links are split equally among the services that cross them.
- **SLAs:** latency-critical *L* ≤ 0.8 · Static; privacy-aware *P* ≥ Static + 15; energy-constrained *E* ≤ 0.85 · Static.
- **Approaches compared:**
  - *independent*: each service deploys its single-tenant optimum;
  - *proposed*: contention-aware assignment over per-intent candidate libraries learned by MC control;
  - *proposed + admission control*: a request is admitted only if all admitted SLAs still hold;
  - *joint search*: over the libraries, as a reference for N ≤ 3.

### Accuracy calibration (E8)

FedAvg on the scikit-learn digits dataset: 10 clients, Dirichlet(0.5) label split, MLP, 60 rounds, 8 seeds.

- **CF**: 8- to 2-bit stochastic quantization changes accuracy by −0.01 to +0.03 points, within the seed-to-seed variation; −0.2 is kept as a conservative value.
- **PrF**: DP-FedAvg with clipping 1.0 and noise multiplier 0.35 costs 1.46 ± 0.73 points, giving the value −1.5. No formal privacy budget is claimed for this setting.

To repeat the check on MNIST, run `run_step("e8", DATASET="mnist")` in the notebook (downloads about 15 MB once). If the measured changes differ, update `accuracy_delta` in `params.py` and rerun all steps.

## Experiments

| Step | Script | Purpose |
|---|---|---|
| e1 | `e1_main_comparison.py` | All strategies per intent under perturbation, ablation |
| e3 | `e3_e6_e7.py e3` | Intent → constraints → feasible set → workflow → KPIs |
| e6 | `e3_e6_e7.py e6` | ±5/±10 pp sweep of the dominant weight |
| e7 | `e3_e6_e7.py e7` | Hybrid intent: latency limit + accuracy floor, latency–accuracy front |
| e4 | `e4_qos_loop.py` | Persistent, transient and late disturbances; three controllers |
| e5 | `e5_multitenant.py` | 1–10 concurrent services, SLA satisfaction, admission, runtime |
| e8 | `e8_fl_sanity.py` | Training check of the CF and PrF accuracy effects |
| table, figs | `make_table.py`, `make_figures.py` | Paper table and figures |
