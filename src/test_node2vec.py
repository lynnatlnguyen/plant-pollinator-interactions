"""Tests for src/node2vec.py. Run from the repo root:
    python -m src.test_node2vec
(or `pytest src/test_node2vec.py` if pytest is installed).
"""
import os
import subprocess
import sys
from collections import Counter, defaultdict
from types import SimpleNamespace

import networkx as nx
import numpy as np

from src.node2vec import (PairScorer, adjacency_lists, biased_walks, embed, get_embedding,
                          n2v_classifier_score, n2v_dot_score)

# tiny bipartite graph: plants 0,1,2 / pollinators 0,1 (node IDs 3,4)
TINY = np.array([[1, 1],
                 [1, 1],
                 [1, 0]], dtype=float)


def reference_probs(G, prev, cur, p, q):
    """Textbook Node2Vec transition probabilities, including the distance-1 case."""
    w = {}
    for x in G[cur]:
        if x == prev:
            w[x] = 1 / p
        elif G.has_edge(x, prev):
            w[x] = 1
        else:
            w[x] = 1 / q
    z = sum(w.values())
    return {x: a / z for x, a in w.items()}


def tiny_graph():
    n_p = TINY.shape[0]
    G = nx.Graph()
    for i, j in np.argwhere(TINY > 0):
        G.add_edge(int(i), int(j) + n_p)
    return G


def empirical_transitions(W):
    counts = defaultdict(Counter)
    for prev, cur, nxt in zip(W[:, :-2].ravel(), W[:, 1:-1].ravel(), W[:, 2:].ravel()):
        counts[(prev, cur)][nxt] += 1
    return counts


def check_transitions(p, q, tol=0.02):
    G = tiny_graph()
    W = biased_walks(TINY, p, q, walk_length=30, num_walks=4000, seed=1)
    for (prev, cur), c in empirical_transitions(W).items():
        total = sum(c.values())
        if total < 2000:
            continue
        ref = reference_probs(G, prev, cur, p, q)
        for x, pr in ref.items():
            assert abs(c[x] / total - pr) < tol, (p, q, prev, cur, x, c[x] / total, pr)


def test_walks_stay_on_edges_and_alternate_sides():
    n_p = TINY.shape[0]
    W = biased_walks(TINY, 0.5, 2.0, walk_length=15, num_walks=50, seed=3)
    for a, b in zip(W[:, :-1].ravel(), W[:, 1:].ravel()):
        assert (a < n_p) != (b < n_p), "walk stayed on one side"
        i, j = (a, b - n_p) if a < n_p else (b, a - n_p)
        assert TINY[i, j] > 0, "walk used a non-edge"


def test_p_q_equal_one_gives_uniform_walks():
    """A1: with p = q = 1 every neighbor of cur, including prev, has probability 1/deg."""
    check_transitions(1.0, 1.0)
    G = tiny_graph()
    for prev, cur in [(0, 3), (1, 4), (3, 0), (4, 2)]:
        if G.has_edge(prev, cur):
            ref = reference_probs(G, prev, cur, 1.0, 1.0)
            assert all(abs(v - 1 / G.degree(cur)) < 1e-12 for v in ref.values())


def test_general_p_q_match_reference():
    for p, q in [(0.25, 4.0), (4.0, 0.25), (0.25, 1.0), (4.0, 1.0), (1.0, 0.25)]:
        check_transitions(p, q)


def test_only_ratio_of_p_to_q_matters():
    """In a bipartite graph (p, q) and (c p, c q) give identical walks."""
    ref = biased_walks(TINY, 1.0, 1.0, 20, 20, seed=5)
    for p, q in [(0.25, 0.25), (4.0, 4.0)]:
        assert np.array_equal(ref, biased_walks(TINY, p, q, 20, 20, seed=5))
    ref = biased_walks(TINY, 0.25, 1.0, 20, 20, seed=5)
    assert np.array_equal(ref, biased_walks(TINY, 1.0, 4.0, 20, 20, seed=5))


def test_node_ids_distinct_and_every_node_starts_walks():
    W = biased_walks(TINY, 1, 1, 5, 3, seed=0)
    assert set(W[:, 0]) == set(range(5)) and W.shape == (15, 5)


def test_embeddings_reproducible_in_process_and_across_hash_seeds():
    """A2: workers=1 + seed + stable hash => identical embeddings, even when Python's
    string hashing differs between runs."""
    Z1 = embed(TINY, 1, 1, dim=8, walk_length=10, num_walks=5, seed=7)
    Z2 = embed(TINY, 1, 1, dim=8, walk_length=10, num_walks=5, seed=7)
    assert np.array_equal(Z1[0], Z2[0]) and np.array_equal(Z1[1], Z2[1])

    code = ("import numpy as np; from src.node2vec import embed; "
            "T=np.array([[1,1],[1,1],[1,0]],float); "
            "Zp,Za=embed(T,1,1,dim=8,walk_length=10,num_walks=5,seed=7); "
            "print(repr(float(Zp.sum()+Za.sum())))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": h}, check=True).stdout
            for h in ("0", "123", "999")}
    assert len(outs) == 1, f"embeddings depend on PYTHONHASHSEED: {outs}"
    assert outs == {repr(float(Z1[0].sum() + Z1[1].sum())) + "\n"}


def _fake_split(seed=0, n_p=30, n_a=40, density=0.15):
    from src.split import split_edges
    rng = np.random.default_rng(seed)
    B = (rng.random((n_p, n_a)) < density).astype(int)
    B[:, 0] = 1  # make sure no empty row/column
    B[0, :] = 1
    return B, split_edges(B, seed=seed)


def test_scores_never_depend_on_validation_or_test_edges():
    """Replace val/test positives and negatives with garbage: scores must not change."""
    B, s = _fake_split()
    kw = dict(dim=8, walk_length=10, num_walks=3, epochs=2)
    scored = {}
    for name, fn in [("dot", lambda sp: n2v_dot_score(sp, **kw)),
                     ("lr", lambda sp: n2v_classifier_score(sp, "hadamard", "lr", lazy=False, **kw)),
                     ("rf", lambda sp: n2v_classifier_score(sp, "concat", "rf", lazy=False, **kw))]:
        scored[name] = np.asarray(fn(s))
    clean = SimpleNamespace(shape=s.shape, train_pos=s.train_pos, train_neg=s.train_neg,
                            train_matrix=s.train_matrix)
    for name, fn in [("dot", lambda sp: n2v_dot_score(sp, **kw)),
                     ("lr", lambda sp: n2v_classifier_score(sp, "hadamard", "lr", lazy=False, **kw)),
                     ("rf", lambda sp: n2v_classifier_score(sp, "concat", "rf", lazy=False, **kw))]:
        assert np.array_equal(scored[name], np.asarray(fn(clean))), name


def test_pairscorer_matches_full_matrix_and_split_seed_is_stable():
    B, s = _fake_split(seed=1)
    kw = dict(dim=8, walk_length=10, num_walks=3, epochs=2)
    lazy = n2v_classifier_score(s, "l1", "lr", lazy=True, **kw)
    assert isinstance(lazy, PairScorer)
    full = lazy.toarray()
    pairs = s.test_pos
    assert np.allclose(lazy[pairs[:, 0], pairs[:, 1]], full[pairs[:, 0], pairs[:, 1]])
    Zp, Za = get_embedding(s, **kw)
    assert np.array_equal(Zp, get_embedding(s, **kw)[0])  # cached


ALL = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for t in ALL:
        t()
        print("ok  ", t.__name__)
    print(f"{len(ALL)} tests passed")
