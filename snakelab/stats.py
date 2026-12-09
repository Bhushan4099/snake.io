"""Small, dependency-free statistics helpers (numpy + math only).

* exact_permutation_test: two-sided test on the difference of means, enumerating
  every split of the pooled values (exact for small samples such as 5 seed means).
* mann_whitney_u: two-sided Mann-Whitney U test with average ranks for ties and the
  tie-corrected normal approximation (appropriate for the large per-game samples).
* bootstrap_ci: percentile bootstrap confidence interval of the mean.
* holm: Holm-Bonferroni adjusted p-values for a family of comparisons.
"""
import itertools
import math

import numpy as np


def exact_permutation_test(a, b):
    """Two-sided exact permutation p-value for mean(a) - mean(b).
    Returns (diff, p). p counts splits whose |diff| >= observed |diff| (incl. itself)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    pooled = np.concatenate([a, b])
    n, na = len(pooled), len(a)
    total = pooled.sum()
    obs = a.mean() - b.mean()
    tol = 1e-12 * max(1.0, abs(obs))
    hits = count = 0
    for idx in itertools.combinations(range(n), na):
        sa = pooled[list(idx)].sum()
        d = sa / na - (total - sa) / (n - na)
        count += 1
        if abs(d) >= abs(obs) - tol:
            hits += 1
    return float(obs), hits / count


def _rank_avg(x):
    """1-based ranks with ties given their average rank."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def mann_whitney_u(a, b):
    """Two-sided Mann-Whitney U (normal approximation, tie-corrected, no continuity
    correction). Returns dict(u, z, p, a12) where a12 = P(A > B) + 0.5 P(A = B)
    (Vargha-Delaney effect size; 0.5 = no difference)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n1, n2 = len(a), len(b)
    ranks = _rank_avg(np.concatenate([a, b]))
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    _, counts = np.unique(np.concatenate([a, b]), return_counts=True)
    n = n1 + n2
    tie = float((counts ** 3 - counts).sum())
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        z, p = 0.0, 1.0
    else:
        z = (u - mu) / math.sqrt(var)
        p = math.erfc(abs(z) / math.sqrt(2.0))
    return {"u": float(u), "z": float(z), "p": float(min(1.0, p)), "a12": float(u / (n1 * n2))}


def bootstrap_ci(x, n_boot=10_000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for the mean of x. Returns (low, high)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, returned in the input order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i]))
        adj[i] = running
    return adj.tolist()
