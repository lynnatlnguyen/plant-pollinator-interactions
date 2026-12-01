"""Leakage-safe edge split and negative sampling for one bipartite network.

Input B: 0/1 matrix (plants x pollinators), e.g. a DataFrame from data.load_all().
Every edge array holds integer positions (plant_idx, pollinator_idx) into B;
use B.index / B.columns to get species names back.
"""
import warnings
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Split:
    shape: tuple
    train_pos: np.ndarray  # (k, 2) array of (plant_idx, pollinator_idx)
    val_pos: np.ndarray
    test_pos: np.ndarray
    train_neg: np.ndarray
    val_neg: np.ndarray
    test_neg: np.ndarray
    info: dict = field(default_factory=dict)

    def train_matrix(self):
        """Biadjacency from train positives ONLY. The only graph any method may see."""
        A = np.zeros(self.shape, dtype=float)
        A[self.train_pos[:, 0], self.train_pos[:, 1]] = 1
        return A


NEGATIVE_SCHEMES = ("uniform", "degree_matched")


def split_edges(B, fracs=(0.7, 0.1, 0.2), neg_ratio=1, seed=0, negatives="uniform"):
    """Split edges into train/val/test positives and draw disjoint negatives.

    negatives="uniform": non-edges drawn uniformly at random.
    negatives="degree_matched": each positive (u, v) is paired with a non-edge whose
        TRAIN-graph degree product k_u * k_v is as close as possible (see
        _degree_matched_negatives). This is exactly the quantity preferential
        attachment scores, so PA is pushed toward chance by construction.
    The positive split depends only on `seed`, so both schemes share the same positives.
    """
    if negatives not in NEGATIVE_SCHEMES:
        raise ValueError(f"negatives must be one of {NEGATIVE_SCHEMES}")
    B = np.asarray(B)
    rng = np.random.default_rng(seed)
    n_p, n_a = B.shape

    pos = np.argwhere(B > 0)
    pos = pos[rng.permutation(len(pos))]
    E = len(pos)

    # 1) Coverage: walk the shuffled edges and force an edge into train if either
    #    endpoint has no train edge yet, so every node keeps >= 1 train edge.
    forced = np.zeros(E, dtype=bool)
    plant_seen = np.zeros(n_p, dtype=bool)
    poll_seen = np.zeros(n_a, dtype=bool)
    for k, (i, j) in enumerate(pos):
        if not (plant_seen[i] and poll_seen[j]):
            forced[k] = True
            plant_seen[i] = poll_seen[j] = True

    # 2) Fill train up to its quota, then split the rest into val/test.
    n_train_target = int(round(fracs[0] * E))
    rest = pos[~forced]
    n_extra = max(0, n_train_target - int(forced.sum()))
    train_pos = np.vstack([pos[forced], rest[:n_extra]])
    remaining = rest[n_extra:]
    n_val = int(round(len(remaining) * fracs[1] / (fracs[1] + fracs[2])))
    val_pos, test_pos = remaining[:n_val], remaining[n_val:]

    # 3) Negatives: non-edges of the FULL network, disjoint across splits.
    non = np.argwhere(B == 0)
    non = non[rng.permutation(len(non))]
    sizes = np.array([len(train_pos), len(val_pos), len(test_pos)]) * neg_ratio
    if sizes.sum() > len(non):
        warnings.warn(f"only {len(non)} non-edges; scaling negatives down")
        sizes = (sizes * len(non) / sizes.sum()).astype(int)
    if negatives == "uniform":
        c = np.cumsum(sizes)
        train_neg, val_neg, test_neg = non[:c[0]], non[c[0]:c[1]], non[c[1]:c[2]]
    else:
        A = np.zeros(B.shape)
        A[train_pos[:, 0], train_pos[:, 1]] = 1
        train_neg, val_neg, test_neg = _degree_matched_negatives(
            A, non, [train_pos, val_pos, test_pos], sizes, rng)

    info = {
        "negatives": negatives,
        "n_edges": E,
        "n_forced": int(forced.sum()),
        "frac_train": len(train_pos) / E,
        "frac_val": len(val_pos) / E,
        "frac_test": len(test_pos) / E,
        "quota_exceeded": bool(forced.sum() > n_train_target),
        # degree-1 nodes: their only edge is always in train, so never evaluated
        "deg1_plants": int((B.sum(axis=1) == 1).sum()),
        "deg1_pollinators": int((B.sum(axis=0) == 1).sum()),
    }
    s = Split(B.shape, train_pos, val_pos, test_pos, train_neg, val_neg, test_neg, info)
    info.update(degree_match_quality(s))
    return s


def _train_log_degree_product(A, pairs):
    kp, ka = A.sum(axis=1), A.sum(axis=0)
    return np.log(kp[pairs[:, 0]] * ka[pairs[:, 1]])


def _degree_matched_negatives(A, non, pos_sets, sizes, rng):
    """For every positive, draw an unused non-edge with the nearest train-graph degree
    product (exact match when available, ties broken at random). Positives from all three
    splits are processed in one random interleaved order, so no split gets systematically
    better matches when high-degree non-edges run out. `non` is already shuffled.

    Degrees come from the TRAIN graph: that is what every method (and PA) sees, and every
    node has train degree >= 1, so the log is defined.
    """
    kp, ka = A.sum(axis=1).astype(np.int64), A.sum(axis=0).astype(np.int64)
    non_dp = kp[non[:, 0]] * ka[non[:, 1]]
    order = np.argsort(non_dp, kind="stable")  # stable keeps the random shuffle as tie-break
    non, non_dp = non[order], non_dp[order]
    values, starts = np.unique(non_dp, return_index=True)
    ends = np.r_[starts[1:], len(non_dp)]
    nxt = starts.copy()  # next unused non-edge within each degree-product group
    log_values = np.log(values)

    # one positive per requested negative (neg_ratio > 1 reuses positives cyclically)
    jobs = []
    for split_id, (P, n) in enumerate(zip(pos_sets, sizes)):
        if n == 0 or len(P) == 0:
            continue
        idx = np.resize(np.arange(len(P)), n)
        jobs += [(split_id, P[i]) for i in idx]
    jobs = [jobs[i] for i in rng.permutation(len(jobs))]

    picked = [[], [], []]
    for split_id, (u, v) in jobs:
        target = np.log(kp[u] * ka[v])
        g = int(np.searchsorted(log_values, target))
        lo, hi = g - 1, g  # scan outward to the nearest group that still has non-edges
        while True:
            while lo >= 0 and nxt[lo] >= ends[lo]:
                lo -= 1
            while hi < len(values) and nxt[hi] >= ends[hi]:
                hi += 1
            if lo < 0 and hi >= len(values):
                raise RuntimeError("ran out of non-edges")  # guarded by `sizes` upstream
            if hi >= len(values) or (lo >= 0 and target - log_values[lo] <= log_values[hi] - target):
                g = lo
            else:
                g = hi
            break
        picked[split_id].append(non[nxt[g]])
        nxt[g] += 1
    return tuple(np.array(p, dtype=int).reshape(-1, 2) for p in picked)


def degree_match_quality(s):
    """How well negatives match positives on train-graph log degree product, per split.
    gap = mean log(k_u k_v) of positives minus negatives (0 = perfectly matched;
    exp(gap) is the ratio of geometric-mean degree products)."""
    A = s.train_matrix()
    out = {}
    for name, P, N in [("train", s.train_pos, s.train_neg), ("val", s.val_pos, s.val_neg),
                       ("test", s.test_pos, s.test_neg)]:
        if len(P) and len(N):
            out[f"logdp_gap_{name}"] = float(_train_log_degree_product(A, P).mean()
                                             - _train_log_degree_product(A, N).mean())
    return out


def check_no_leakage(s, B):
    """Raise AssertionError if any leakage rule is broken."""
    B = np.asarray(B)
    as_set = lambda a: set(map(tuple, a))
    tr, va, te = as_set(s.train_pos), as_set(s.val_pos), as_set(s.test_pos)
    ntr, nva, nte = as_set(s.train_neg), as_set(s.val_neg), as_set(s.test_neg)
    full = as_set(np.argwhere(B > 0))

    assert len(tr) + len(va) + len(te) == len(full) and tr | va | te == full, \
        "positive splits are not a partition of the edges"
    assert not ((ntr | nva | nte) & full), "a negative is a real edge"
    assert not (ntr & nva or ntr & nte or nva & nte), "negative splits overlap"
    A = s.train_matrix()
    assert as_set(np.argwhere(A > 0)) == tr, "train graph contains non-train edges"
    assert (A.sum(axis=1) > 0).all() and (A.sum(axis=0) > 0).all(), \
        "a node has no train edge"
