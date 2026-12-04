"""
Training-based sanity check of the accuracy proxy (R3.C1).

Real FedAvg training (NumPy only) partitioned non-IID over clients with a
Dirichlet(alpha) label split. Model: MLP (input-32-10 for digits,
input-64-10 for MNIST), ReLU, softmax.
Datasets (set with dataset=... or the environment variable DATASET):
  digits : scikit-learn digits, 1797 8x8 images, bundled (no download)
  mnist  : MNIST via scikit-learn fetch_openml (downloads ~15 MB once;
           a random subset of MNIST_N images is used to keep runs short)

Variants (the learning functions whose accuracy effect the proxy encodes):
  baseline : full-precision updates
  CF       : 8-bit stochastic uniform quantization of each client update
             (4x smaller than 32-bit; matches cf_size_factor = 0.25)
  PrF      : client-level differential privacy (DP-FedAvg): each update is
             clipped to L2 norm `clip`, and Gaussian noise with standard
             deviation z * clip / n_clients is added to the average
  CF+PrF   : both (checks whether the effects add up as the proxy assumes)
Reported: final test accuracy (mean of the last 5 rounds) over several seeds.
No formal privacy budget is claimed for the noise multipliers used.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load(seed, dataset="digits", mnist_n=10000):
    if dataset == "mnist":
        from sklearn.datasets import fetch_openml
        X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False, cache=True)
        X, y = X / 255.0, y.astype(int)
        sub = np.random.default_rng(seed).choice(len(y), size=mnist_n, replace=False)
        X, y = X[sub], y[sub]
    else:
        X, y = load_digits(return_X_y=True)
        X = X / 16.0
    return train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)


def dirichlet_split(y, n_clients, alpha, rng):
    idx = [[] for _ in range(n_clients)]
    for c in np.unique(y):
        ids = rng.permutation(np.where(y == c)[0])
        props = rng.dirichlet(alpha * np.ones(n_clients))
        cuts = (np.cumsum(props) * len(ids)).astype(int)[:-1]
        for k, part in enumerate(np.split(ids, cuts)):
            idx[k].extend(part.tolist())
    return [np.array(i) for i in idx]


def init(rng, sizes=(64, 32, 10)):
    return [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])] + \
           [np.zeros(b) for b in sizes[1:]]


def forward(w, X):
    W1, W2, b1, b2 = w
    h = np.maximum(0, X @ W1 + b1)
    z = h @ W2 + b2
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
    return h, p


def grads(w, X, y):
    W1, W2, b1, b2 = w
    h, p = forward(w, X)
    d = p.copy(); d[np.arange(len(y)), y] -= 1; d /= len(y)
    gW2 = h.T @ d; gb2 = d.sum(0)
    dh = (d @ W2.T) * (h > 0)
    gW1 = X.T @ dh; gb1 = dh.sum(0)
    return [gW1, gW2, gb1, gb2]


def local_train(w, X, y, epochs, lr, bs, rng):
    w = [a.copy() for a in w]
    for _ in range(epochs):
        perm = rng.permutation(len(y))
        for s in range(0, len(y), bs):
            b = perm[s:s + bs]
            g = grads(w, X[b], y[b])
            w = [a - lr * ga for a, ga in zip(w, g)]
    return w


def flat(ws): return np.concatenate([a.ravel() for a in ws])


def unflat(v, like):
    out, i = [], 0
    for a in like:
        out.append(v[i:i + a.size].reshape(a.shape)); i += a.size
    return out


def quantize(v, bits, rng):
    """Stochastic uniform quantization to 2^bits levels over [min, max] (unbiased)."""
    lo, hi = v.min(), v.max()
    if hi == lo:
        return v.copy()
    L = 2 ** bits - 1
    s = (v - lo) / (hi - lo) * L
    q = np.floor(s) + (rng.random(v.shape) < (s - np.floor(s)))
    return lo + q / L * (hi - lo)


def accuracy(w, X, y):
    return float((forward(w, X)[1].argmax(1) == y).mean())


def run(variant="baseline", seed=0, n_clients=10, alpha=0.5, rounds=60, epochs=2,
        lr=0.1, bs=16, bits=8, clip=1.0, z=1.0, dataset="digits"):
    rng = np.random.default_rng(seed)
    Xtr, Xte, ytr, yte = load(seed, dataset)
    parts = dirichlet_split(ytr, n_clients, alpha, rng)
    w = init(rng, (Xtr.shape[1], 64 if dataset == "mnist" else 32, 10))
    acc = []
    use_cf = variant in ("CF", "CF+PrF")
    use_dp = variant in ("PrF", "CF+PrF")
    for _ in range(rounds):
        g = flat(w); ups, ns = [], []
        for idx in parts:
            if len(idx) == 0:
                continue
            u = flat(local_train(w, Xtr[idx], ytr[idx], epochs, lr, bs, rng)) - g
            if use_dp:
                u = u * min(1.0, clip / (np.linalg.norm(u) + 1e-12))
            if use_cf:
                u = quantize(u, bits, rng)
            ups.append(u); ns.append(len(idx))
        if use_dp:   # equal weights + Gaussian noise on the average (DP-FedAvg)
            avg = np.mean(ups, axis=0) + rng.normal(0, z * clip / len(ups), g.shape)
        else:
            avg = np.average(ups, axis=0, weights=ns)
        w = unflat(g + avg, w)
        acc.append(accuracy(w, Xte, yte))
    return float(np.mean(acc[-5:])), acc
