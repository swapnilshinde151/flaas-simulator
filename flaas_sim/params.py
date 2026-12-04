"""
Default parameters of the FLaaS analytical simulator.

Values marked [Table II] are the ones reported in Table II of the R0
manuscript. All other values are documented additions needed to make the
model fully specified (they are listed in the README).

All quantities are normalized, illustrative values: results describe
relative trade-offs under the assumed model, not hardware-calibrated
performance.
"""
import copy

LAYERS = ["Device", "Local Edge", "Regional Edge", "Cloud"]
D, LE, RE, CL = 0, 1, 2, 3

DEFAULT_PARAMS = {
    # ---------------- Compute layers [Table II] ----------------
    "compute_score": [1.0, 8.0, 25.0, 100.0],      # normalized
    "comp_energy_coeff": [2.20, 0.60, 0.35, 0.20],  # normalized energy / compute unit
    # Per-layer privacy exposure (higher = more exposed). Addition.
    "layer_exposure": [0.10, 0.25, 0.45, 0.70],
    # Computation latency scale: T_comp = scale * demand / compute_score [ms]
    "comp_latency_scale_ms": 10.0,

    # ---------------- Links between adjacent layers [Table II] ----------------
    # order: Device-LocalEdge, LocalEdge-RegionalEdge, RegionalEdge-Cloud
    "link_delay_ms": [5.0, 12.0, 35.0],
    "link_bw_mbps": [20.0, 200.0, 1000.0],
    "link_tx_energy_per_mb": [1.00, 0.35, 0.10],

    # ---------------- Core FL functions [Table II] ----------------
    # compute demand (normalized) and output data size (MB)
    "core": {
        "DAF":  {"compute": 1.0,  "out_mb": 30.0, "dtype": "raw"},
        "DPrF": {"compute": 2.0,  "out_mb": 20.0, "dtype": "features"},
        "DLF":  {"compute": 10.0, "out_mb": 12.0, "dtype": "update"},
        "DPsF": {"compute": 2.0,  "out_mb": 8.0,  "dtype": "update"},
        "DCF":  {"compute": 3.0,  "out_mb": 10.0, "dtype": "update"},
        "GMUF": {"compute": 12.0, "out_mb": 6.0,  "dtype": "model"},
        "MIF":  {"compute": 4.0,  "out_mb": 4.0,  "dtype": "inference"},
    },

    # ---------------- LFaaS functions [Table II compute and size] ----------------
    # 'size_mb' is the data volume each function moves; its role is
    # function-specific and documented in model.py.
    "lfaas": {
        "SLF":  {"compute": 6.0, "size_mb": 8.0, "accuracy_delta": 0.0},
        "TLF":  {"compute": 4.0, "size_mb": 5.0, "accuracy_delta": 1.0},
        # accuracy_delta of PrF and CF calibrated with the FedAvg sanity check (E8):
        # PrF = DP-FedAvg with noise multiplier 0.35 (measured -1.46 +/- 0.68 pts);
        # CF  = stochastic quantization, measured change -0.01..+0.03 pts over 8..2 bits;
        #       -0.2 kept as a conservative value.
        "PrF":  {"compute": 3.0, "size_mb": 0.5, "accuracy_delta": -1.5},  # size: key-exchange overhead (R0 Table II: 6 MB)
        "EMUF": {"compute": 3.0, "size_mb": 8.0, "accuracy_delta": 0.0},
        "CF":   {"compute": 2.0, "size_mb": 3.0, "accuracy_delta": -0.2},
        "DIF":  {"compute": 5.0, "size_mb": 4.0, "accuracy_delta": 0.0},
    },
    # Function-specific effect parameters (additions)
    "tlf_dlf_compute_factor": 0.7,   # TLF: fewer local epochs needed
    "slf_offload_fraction": 0.6,     # SLF: share of DLF compute moved off the device (6/10)
    "cf_size_factor": 0.25,          # CF: update size after compression (3/12)
    "inference_result_mb": 0.4,      # size of one inference response
    "prf_exposure_factor": 0.2,      # PrF: residual exposure of protected updates
    "n_inference_requests": 5,       # inference requests served per round

    # Sensitivity of each data type for the privacy score (addition)
    "data_sensitivity": {
        "raw": 1.0, "features": 0.7, "activations": 0.6,
        "update": 0.5, "model": 0.1, "inference": 0.1,
    },

    # Accuracy proxy baseline (score on a 0-100 scale)
    "base_accuracy": 85.0,

    # ---------------- Allowed layers (descriptor placement options) ----------------
    # Mandatory constraints from the paper: DAF on device, aggregation
    # (DCF, EMUF, GMUF) not on device. Global aggregation and model serving
    # span all sites and are therefore placed at Regional Edge or Cloud.
    "allowed_layers": {
        "DAF":  [D],
        "DPrF": [D, LE, RE, CL],
        "DLF":  [D, LE, RE, CL],
        "DPsF": [D, LE, RE, CL],
        "DCF":  [LE, RE, CL],
        "GMUF": [RE, CL],
        "MIF":  [RE, CL],
        "SLF":  [LE, RE],
        "TLF":  [D, LE, RE, CL],
        "PrF":  [D, LE],
        "EMUF": [LE, RE],
        "CF":   [D, LE],
        "DIF":  [D, LE],
    },

    # ---------------- Intents: weights (wL, wE, wP, wA) [Table II] ----------------
    "intents": {
        "Latency-Critical":   {"wL": 0.60, "wE": 0.15, "wP": 0.10, "wA": 0.15},
        "Privacy-Aware":      {"wL": 0.15, "wE": 0.15, "wP": 0.60, "wA": 0.10},
        "Energy-Constrained": {"wL": 0.20, "wE": 0.55, "wP": 0.10, "wA": 0.15},
    },

    # ---------------- Monte Carlo perturbation ----------------
    "perturbation": 0.08,   # +/- 8 % uniform on compute, link and energy parameters
}


def get_params(**overrides):
    """Return a deep copy of the default parameters with optional overrides."""
    p = copy.deepcopy(DEFAULT_PARAMS)
    for k, v in overrides.items():
        p[k] = v
    return p
