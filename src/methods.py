"""Shared method interface for the final benchmark.

Every method is a `Method(name, score, grid)`:
    score(split, **config) -> np.ndarray of shape split.shape
        A score for EVERY (plant, pollinator) pair; higher = more likely an interaction.
        It may use split.train_matrix(), split.train_pos and split.train_neg ONLY.
        It must never read split.val_* or split.test_*.
    grid: list of config dicts. src.evaluate picks the config with the best validation
        ROC-AUC (ties -> earliest in the list, so put simpler configs first) and then
        scores the test set once with that config. Parameter-free methods use [{}].

To add a method (e.g. Node2Vec), write a score function and register it in METHODS, or
in a separate module that calls `register(...)`; src.evaluate picks it up by name.
"""
from dataclasses import dataclass, field
from typing import Callable, List

import numpy as np
from scipy.stats import rankdata

from src.heuristics import HEURISTICS, l3_normalized, preferential_attachment


@dataclass
class Method:
    name: str
    score: Callable  # score(split, **config) -> (n_plants, n_pollinators) array
    grid: List[dict] = field(default_factory=lambda: [{}])


def memo(split, key, fn):
    """Cache per-split work (an SVD, a rank matrix) that several configs reuse."""
    cache = split.__dict__.setdefault("_memo", {})
    if key not in cache:
        cache[key] = fn()
    return cache[key]


# ---------------------------------------------------------------- low-rank (SVD)
SVD_RANKS = [1, 2, 4, 8, 16, 32]


def svd_score(split, k):
    """Rank-k truncated SVD reconstruction of the train biadjacency matrix:
    S = U_k diag(sigma_k) V_k^T. k is capped at min(n_plants, n_pollinators)."""
    U, sig, Vt = memo(split, "svd", lambda: np.linalg.svd(split.train_matrix(),
                                                          full_matrices=False))
    k = min(k, len(sig))
    # numpy 2.0 + macOS Accelerate emits spurious divide/overflow warnings from this
    # matmul; the result is finite and matches einsum exactly.
    with np.errstate(all="ignore"):
        return (U[:, :k] * sig[:k]) @ Vt[:k]


# ---------------------------------------------------------------- PA + L3 hybrid
HYBRID_ALPHAS = [round(a, 1) for a in np.linspace(0, 1, 11)]


def _percentile_rank(S):
    return rankdata(S, method="average").reshape(S.shape) / S.size


def hybrid_score(split, alpha):
    """alpha * rank(PA) + (1 - alpha) * rank(normalized L3), ranks taken over all pairs
    of the network so the two scores are on a common scale. alpha=1 is PA, alpha=0 is L3."""
    r_pa = memo(split, "rank_PA",
                lambda: _percentile_rank(preferential_attachment(split.train_matrix())))
    r_l3 = memo(split, "rank_L3_norm",
                lambda: _percentile_rank(l3_normalized(split.train_matrix())))
    return alpha * r_pa + (1 - alpha) * r_l3


# ---------------------------------------------------------------- registry
METHODS = {}


def register(method):
    METHODS[method.name] = method
    return method


for _name, _fn in HEURISTICS.items():
    register(Method(_name, lambda split, _fn=_fn: _fn(split.train_matrix())))
register(Method("SVD", svd_score, [{"k": k} for k in SVD_RANKS]))
register(Method("Hybrid_PA_L3", hybrid_score, [{"alpha": a} for a in HYBRID_ALPHAS]))

import src.node2vec_methods  # noqa: F401,E402
