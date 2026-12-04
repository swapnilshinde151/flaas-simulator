"""
FL workflow model and vectorized KPI evaluation.

A workflow is the core FL chain with the selected LFaaS functions inserted
at fixed positions (single representative chain per FL round):

    DAF -> DPrF -> [TLF] -> DLF -> [SLF] -> [PrF] -> [CF] -> DPsF
        -> DCF -> [EMUF] -> GMUF -> MIF -> [DIF]

A placement assigns every function of the workflow to a layer
(0=Device, 1=Local Edge, 2=Regional Edge, 3=Cloud).

Per-round KPIs
--------------
Latency  = sum of computation times + sum of transfer times (sequential).
           T_comp = scale * demand / compute_score(layer)
           T_comm = sum over crossed links of (delay + 8000 * MB / bw_Mbps)  [ms]
Energy   = sum of comp_energy_coeff(layer) * demand
           + sum over crossed links of tx_energy_per_mb * MB
Comm     = sum over transfers of MB * (number of links crossed)
Privacy  P = 100 * (1 - X / X_max), with cumulative exposure
           X = sum_f  sensitivity(input type of f) * pi_f * exposure(layer of f)
           pi_f = prf_exposure_factor for update data processed after PrF, else 1;
           X_max = largest exposure of any candidate configuration (common
           reference for all workflows, so that scores are comparable and lie
           in [0, 100]; computed by privacy_reference()).
Accuracy A = base_accuracy + sum of accuracy_delta of selected LFaaS functions
           (illustrative proxy, not a trained-model measurement).

LFaaS function effects (descriptor semantics)
---------------------------------------------
SLF  : executes a share of DLF compute at its own layer; DLF -> SLF carries
       activations (SLF size_mb) instead of the full update.
TLF  : reduces DLF compute (tlf_dlf_compute_factor); downloads a source model
       (TLF size_mb) from the Cloud to its layer; passes features through.
PrF  : lowers the exposure of downstream update data (prf_exposure_factor);
       exchanges masking/key material (PrF size_mb) with the DCF layer.
CF   : scales downstream update sizes by cf_size_factor.
EMUF : pre-aggregates at its layer; sends a partial aggregate (EMUF size_mb,
       scaled by CF) to GMUF and takes over its compute share from GMUF.
DIF  : serves inference requests from its own layer instead of the MIF layer;
       receives the deployed model (DIF size_mb) from MIF.
Round closure: the global model (GMUF output) is broadcast back to DLF.
"""
import itertools
import numpy as np

CORE = ["DAF", "DPrF", "DLF", "DPsF", "DCF", "GMUF", "MIF"]
LFAAS = ["SLF", "TLF", "PrF", "EMUF", "CF", "DIF"]
CHAIN_ORDER = ["DAF", "DPrF", "TLF", "DLF", "SLF", "PrF", "CF", "DPsF",
               "DCF", "EMUF", "GMUF", "MIF", "DIF"]
N_LAYERS = 4


def build_workflow(selected):
    """Return the ordered workflow for a set of selected LFaaS functions."""
    sel = set(selected)
    unknown = sel - set(LFAAS)
    if unknown:
        raise ValueError(f"Unknown LFaaS functions: {unknown}")
    return [f for f in CHAIN_ORDER if f in CORE or f in sel]


def _path_tables(p):
    """Precompute per layer-pair delay, inverse bandwidth, Tx energy, #links."""
    delay = np.zeros((N_LAYERS, N_LAYERS))
    invbw = np.zeros((N_LAYERS, N_LAYERS))
    tx = np.zeros((N_LAYERS, N_LAYERS))
    nl = np.zeros((N_LAYERS, N_LAYERS))
    for i in range(N_LAYERS):
        for j in range(N_LAYERS):
            lo, hi = min(i, j), max(i, j)
            for k in range(lo, hi):
                delay[i, j] += p["link_delay_ms"][k]
                invbw[i, j] += 1.0 / p["link_bw_mbps"][k]
                tx[i, j] += p["link_tx_energy_per_mb"][k]
                nl[i, j] += 1
    return delay, invbw, tx, nl


def workflow_profile(workflow, p):
    """
    Placement-independent quantities of a workflow: compute demand of each
    function, size and type of the data entering each function, and
    privacy factors.
    """
    sel = set(workflow) & set(LFAAS)
    core, lf = p["core"], p["lfaas"]
    comp = {}
    for f in workflow:
        comp[f] = core[f]["compute"] if f in CORE else lf[f]["compute"]

    # DLF compute (TLF, SLF effects)
    dlf = core["DLF"]["compute"] * (p["tlf_dlf_compute_factor"] if "TLF" in sel else 1.0)
    if "SLF" in sel:
        comp["SLF"] = p["slf_offload_fraction"] * dlf
        comp["DLF"] = (1 - p["slf_offload_fraction"]) * dlf
    else:
        comp["DLF"] = dlf
    # EMUF takes over its share of the aggregation work from GMUF
    if "EMUF" in sel:
        comp["GMUF"] = core["GMUF"]["compute"] - lf["EMUF"]["compute"]

    u = p["cf_size_factor"] if "CF" in sel else 1.0  # update-size factor after CF
    out, dtype_out = {}, {}
    for f in workflow:
        if f in ("DAF", "DPrF", "GMUF", "MIF"):
            out[f] = core[f]["out_mb"]; dtype_out[f] = core[f]["dtype"]
        elif f == "TLF":
            out[f] = core["DPrF"]["out_mb"]; dtype_out[f] = "features"
        elif f == "DLF":
            if "SLF" in sel:
                out[f] = lf["SLF"]["size_mb"]; dtype_out[f] = "activations"
            else:
                out[f] = core["DLF"]["out_mb"]; dtype_out[f] = "update"
        elif f == "SLF":
            out[f] = core["DLF"]["out_mb"]; dtype_out[f] = "update"
        elif f == "PrF":
            out[f] = core["DLF"]["out_mb"]; dtype_out[f] = "update"
        elif f == "CF":
            out[f] = core["DLF"]["out_mb"] * u; dtype_out[f] = "update"
        elif f in ("DPsF", "DCF"):
            out[f] = core[f]["out_mb"] * (u if "CF" in sel else 1.0); dtype_out[f] = "update"
        elif f == "EMUF":
            out[f] = lf["EMUF"]["size_mb"] * u; dtype_out[f] = "update"
        elif f == "DIF":
            out[f] = 0.0; dtype_out[f] = "inference"

    # Size and type of the data entering each function (from its predecessor)
    in_mb, in_type = [], []
    for k, f in enumerate(workflow):
        if k == 0:
            in_mb.append(0.0); in_type.append("raw")
        else:
            prev = workflow[k - 1]
            in_mb.append(out[prev]); in_type.append(dtype_out[prev])
    # DIF receives the deployed model (DIF size_mb) rather than MIF results
    if "DIF" in sel:
        in_mb[workflow.index("DIF")] = lf["DIF"]["size_mb"]
        in_type[workflow.index("DIF")] = "model"

    # Privacy weights per function: sensitivity * PrF factor
    sens = p["data_sensitivity"]
    w_priv = []
    prf_seen = False
    for k, f in enumerate(workflow):
        t = in_type[k]
        pi = p["prf_exposure_factor"] if (prf_seen and t in ("update", "activations")) else 1.0
        w_priv.append(sens[t] * pi)
        if f == "PrF":
            prf_seen = True
    w_priv_max = [sens[t] for t in in_type]

    return {
        "workflow": list(workflow),
        "compute": np.array([comp[f] for f in workflow]),
        "in_mb": np.array(in_mb),
        "w_priv": np.array(w_priv),
        "w_priv_max": np.array(w_priv_max),
        "accuracy": p["base_accuracy"] + sum(lf[f]["accuracy_delta"] for f in sel),
        "selected": sorted(sel),
    }


def evaluate(workflow, placements, p, tables=None, profile=None):
    """
    Vectorized KPI evaluation.

    workflow   : list of function names (from build_workflow)
    placements : int array of shape (N, len(workflow)) or (len(workflow),)
    returns    : dict of arrays of length N (or scalars if a single placement)
    """
    pl = np.atleast_2d(np.asarray(placements, dtype=int))
    single = np.asarray(placements).ndim == 1
    if tables is None:
        tables = _path_tables(p)
    if profile is None:
        profile = workflow_profile(workflow, p)
    delay, invbw, tx, nl = tables
    S = np.asarray(p["compute_score"]); B = np.asarray(p["comp_energy_coeff"])
    Ex = np.asarray(p["layer_exposure"]); scale = p["comp_latency_scale_ms"]
    c, in_mb = profile["compute"], profile["in_mb"]
    idx = {f: k for k, f in enumerate(workflow)}

    def hop(a, b, mb):
        lat = delay[a, b] * (a != b) + 8000.0 * mb * invbw[a, b]
        en = mb * tx[a, b]
        cm = mb * nl[a, b]
        return lat, en, cm

    comp_lat = (scale * c[None, :] / S[pl]).sum(axis=1)
    comp_en = (B[pl] * c[None, :]).sum(axis=1)
    comm_lat = np.zeros(len(pl)); comm_en = np.zeros(len(pl)); comm = np.zeros(len(pl))

    def add(a, b, mb):
        nonlocal comm_lat, comm_en, comm
        l, e, m = hop(a, b, mb)
        comm_lat = comm_lat + l; comm_en = comm_en + e; comm = comm + m

    # Chain transfers
    for k in range(1, len(workflow)):
        add(pl[:, k - 1], pl[:, k], in_mb[k])
    # Round closure: global model back to DLF
    add(pl[:, idx["GMUF"]], pl[:, idx["DLF"]], p["core"]["GMUF"]["out_mb"])
    # Side transfers
    if "TLF" in idx:
        add(np.full(len(pl), 3), pl[:, idx["TLF"]], p["lfaas"]["TLF"]["size_mb"])
    if "PrF" in idx:
        add(pl[:, idx["PrF"]], pl[:, idx["DCF"]], p["lfaas"]["PrF"]["size_mb"])
    # Inference requests from devices to the serving layer
    serve = pl[:, idx["DIF"]] if "DIF" in idx else pl[:, idx["MIF"]]
    n_req, res = p["n_inference_requests"], p["inference_result_mb"]
    for _ in range(int(n_req)):
        add(serve, np.zeros(len(pl), dtype=int), res)

    X = (profile["w_priv"][None, :] * Ex[pl]).sum(axis=1)
    X_max = privacy_reference(p)
    privacy = 100.0 * (1.0 - X / X_max)

    out = {
        "latency_ms": comp_lat + comm_lat,
        "energy": comp_en + comm_en,
        "comm_mb": comm,
        "privacy": privacy,
        "accuracy": np.full(len(pl), profile["accuracy"]),
        "comp_latency_ms": comp_lat, "comm_latency_ms": comm_lat,
        "comp_energy": comp_en, "comm_energy": comm_en,
    }
    if single:
        out = {k: float(v[0]) for k, v in out.items()}
    return out


_PRIV_REF = {}


def privacy_reference(p):
    """Largest cumulative exposure over all candidate configurations.

    X is linear in the per-function layer exposure, so for each LFaaS subset
    the maximum is reached with every function at its most exposed allowed
    layer; the reference is the maximum over all subsets. Cached per
    parameter set."""
    key = (tuple(p["layer_exposure"]), tuple(sorted(p["data_sensitivity"].items())),
           p["prf_exposure_factor"], tuple((f, tuple(v)) for f, v in sorted(p["allowed_layers"].items())))
    if key not in _PRIV_REF:
        Ex = np.asarray(p["layer_exposure"])
        best = 0.0
        for sel in all_subsets():
            wf = build_workflow(sel)
            prof = workflow_profile(wf, p)
            top = np.array([max(Ex[l] for l in p["allowed_layers"][f]) for f in wf])
            best = max(best, float((prof["w_priv"] * top).sum()))
        _PRIV_REF[key] = best
    return _PRIV_REF[key]


def feasible_placements(workflow, p):
    """All feasible placements of a workflow as an int array (N, F)."""
    allowed = [p["allowed_layers"][f] for f in workflow]
    return np.array(list(itertools.product(*allowed)), dtype=int)


def all_subsets():
    """All 2^6 subsets of LFaaS functions."""
    out = []
    for r in range(len(LFAAS) + 1):
        out.extend(itertools.combinations(LFAAS, r))
    return [tuple(s) for s in out]


def design_space_size(p):
    """Number of feasible (selection, placement) configurations."""
    return sum(len(feasible_placements(build_workflow(s), p)) for s in all_subsets())
