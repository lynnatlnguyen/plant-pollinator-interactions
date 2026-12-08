"""Node2Vec for bipartite plant-pollinator networks (A1-A3).

Everything here works on the TRAINING biadjacency matrix A (plants x pollinators) and,
for the classifiers, on split.train_pos / split.train_neg. Nothing reads validation or
test edges.

Node IDs: plants are 0..n_p-1 and pollinators are n_p..n_p+n_a-1, so the two sets can
never collide.

Why only q/p matters here: in a bipartite graph, if a walk goes prev -> cur -> x, then
prev and x are both neighbors of cur, so they are on the same side and never adjacent.
Node2Vec's bias alpha(prev, x) is therefore 1/p when x == prev and 1/q otherwise (the
"distance 1" case never occurs). The walk depends on p and q only through the ratio p/q.
"""
import zlib

import numpy as np
from scipy import sparse

FEATURES = ("hadamard", "concat", "l1", "l2")


# ------------------------------------------------------------------ A1: biased walks
def adjacency_lists(A):
    """CSR neighbor lists over node IDs (plants first, then pollinators)."""
    A = np.asarray(A)
    n_p, n_a = A.shape
    i, j = np.nonzero(A > 0)
    rows = np.r_[i, j + n_p]
    cols = np.r_[j + n_p, i]
    N = n_p + n_a
    M = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N))
    return M.indptr, M.indices


def _uniform_neighbor(cur, indptr, indices, deg, rng):
    return indices[indptr[cur] + (rng.random(len(cur)) * deg[cur]).astype(np.int64)]


def biased_walks(A, p=1.0, q=1.0, walk_length=20, num_walks=10, seed=0):
    """Second-order Node2Vec walks. Returns an int array (num_walks * N, walk_length).

    Each of the num_walks rounds starts one walk from every node, in a fresh random
    order. The first step is uniform; every later step returns to the previous node
    with weight 1/p and moves to any other neighbor with weight 1/q (see module doc).
    All walks advance together with numpy, so there is no Python loop over steps.
    """
    if walk_length < 2:
        raise ValueError("walk_length must be >= 2")
    indptr, indices = adjacency_lists(A)
    deg = np.diff(indptr)
    N = len(deg)
    if (deg == 0).any():
        raise ValueError("a node has no training edge; walks would get stuck")
    rng = np.random.default_rng(seed)

    starts = np.concatenate([rng.permutation(N) for _ in range(num_walks)])
    W = np.empty((len(starts), walk_length), dtype=np.int64)
    W[:, 0] = starts
    W[:, 1] = _uniform_neighbor(starts, indptr, indices, deg, rng)
    for t in range(2, walk_length):
        prev, cur = W[:, t - 2], W[:, t - 1]
        k = deg[cur]
        # P(return) = (1/p) / ((1/p) + (k-1)/q); equals 1 when cur has a single neighbor
        back = rng.random(len(cur)) < q / (q + (k - 1) * p)
        nxt = prev.copy()
        go = ~back
        if go.any():
            c, pv = cur[go], prev[go]
            x = _uniform_neighbor(c, indptr, indices, deg, rng)
            bad = x == pv  # resample until the step leaves prev (k >= 2 here)
            while bad.any():
                x[bad] = _uniform_neighbor(c[bad], indptr, indices, deg, rng)
                bad = x == pv
            nxt[go] = x
        W[:, t] = nxt
    return W


# ------------------------------------------------------------------ A2: skip-gram
def _stable_hash(s):
    """gensim seeds each word vector from hash(word + seed). Python's str hash changes
    with PYTHONHASHSEED, which would break reproducibility, so use crc32 instead."""
    return zlib.crc32(s.encode("utf8"))


def train_embeddings(walks, n_nodes, dim=32, window=10, epochs=5, negative=5, seed=0):
    """Skip-gram with negative sampling (gensim). workers=1 plus a fixed seed and a
    stable hash make the result reproducible. Returns Z of shape (n_nodes, dim)."""
    from gensim.models import Word2Vec

    sentences = walks.astype(str).tolist()
    model = Word2Vec(sentences, vector_size=dim, window=window, min_count=1, sg=1, hs=0,
                     negative=negative, workers=1, epochs=epochs, seed=seed,
                     hashfxn=_stable_hash)
    idx = [model.wv.key_to_index[str(i)] for i in range(n_nodes)]
    return model.wv.vectors[idx].astype(np.float64)


def embed(A, p=1.0, q=1.0, dim=32, walk_length=20, num_walks=10, window=10, epochs=5, seed=0):
    """Walks + skip-gram on the training graph. Returns (Zp, Za): plant and pollinator
    embeddings."""
    A = np.asarray(A)
    n_p = A.shape[0]
    walks = biased_walks(A, p, q, walk_length, num_walks, seed)
    Z = train_embeddings(walks, A.shape[0] + A.shape[1], dim, window, epochs, seed=seed)
    return Z[:n_p], Z[n_p:]


# ------------------------------------------------------------------ A3: edge features
def edge_features(Zp, Za, pairs, kind):
    """Feature vector for each (plant_idx, pollinator_idx) row of `pairs`."""
    zu, zv = Zp[pairs[:, 0]], Za[pairs[:, 1]]
    if kind == "hadamard":
        return zu * zv
    if kind == "concat":
        return np.hstack([zu, zv])
    if kind == "l1":
        return np.abs(zu - zv)
    if kind == "l2":
        return (zu - zv) ** 2
    raise ValueError(f"kind must be one of {FEATURES}")


def make_classifier(clf, seed=0, C=1.0, max_depth=None, n_estimators=100):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if clf == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    if clf == "rf":
        return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                      random_state=seed, n_jobs=1)
    raise ValueError("clf must be 'lr' or 'rf'")


def fit_edge_classifier(Zp, Za, train_pos, train_neg, feature, clf, seed=0, **clf_kw):
    """Fit on training positives and training negatives ONLY."""
    X = np.vstack([edge_features(Zp, Za, train_pos, feature),
                   edge_features(Zp, Za, train_neg, feature)])
    y = np.r_[np.ones(len(train_pos)), np.zeros(len(train_neg))]
    model = make_classifier(clf, seed, **clf_kw)
    return model.fit(X, y)


class PairScorer:
    """Behaves like an (n_plants, n_pollinators) score matrix for the lookups the
    benchmark makes, S[rows, cols], but computes only the requested pairs. Scoring all
    pairs of a 456 x 1044 network with a random forest would otherwise cost about 50x
    more than scoring the held-out pairs. Use .toarray() for the full matrix."""

    def __init__(self, shape, pair_fn):
        self.shape = shape
        self._fn = pair_fn

    def __getitem__(self, idx):
        rows, cols = idx
        pairs = np.column_stack([np.asarray(rows), np.asarray(cols)])
        return self._fn(pairs)

    def toarray(self, chunk=50_000):
        n_p, n_a = self.shape
        grid = np.column_stack([np.repeat(np.arange(n_p), n_a), np.tile(np.arange(n_a), n_p)])
        out = np.concatenate([self._fn(grid[s:s + chunk]) for s in range(0, len(grid), chunk)])
        return out.reshape(self.shape)

    def __array__(self, dtype=None, copy=None):
        arr = self.toarray()
        return arr if dtype is None else arr.astype(dtype)


def split_seed(split):
    """Deterministic seed from the training positives, so each split (network x seed)
    gets its own reproducible walks, embeddings and classifier."""
    return zlib.crc32(np.ascontiguousarray(split.train_pos).tobytes()) % (2 ** 31)


def _cache(split):
    return split.__dict__.setdefault("_memo", {})


def get_embedding(split, p=1.0, q=1.0, dim=32, walk_length=20, num_walks=10,
                  window=10, epochs=5):
    """Embeddings for a split, cached so every classifier/feature config reuses them."""
    key = ("n2v_emb", p, q, dim, walk_length, num_walks, window, epochs)
    c = _cache(split)
    if key not in c:
        c[key] = embed(split.train_matrix(), p, q, dim, walk_length, num_walks, window,
                       epochs, seed=split_seed(split))
    return c[key]


def n2v_dot_score(split, **emb_kw):
    """Unsupervised reference: score = z_u . z_v. No classifier, no negatives."""
    Zp, Za = get_embedding(split, **emb_kw)
    return Zp @ Za.T


def n2v_classifier_score(split, feature="hadamard", clf="lr", C=1.0, max_depth=None,
                         lazy=True, **emb_kw):
    """Edge-feature classifier on Node2Vec embeddings, trained on train_pos + train_neg
    only (never val/test). Returns a PairScorer (or a full matrix if lazy=False)."""
    Zp, Za = get_embedding(split, **emb_kw)
    # Fitted models are NOT cached: a forest on the largest network is large, and each
    # config is fitted once per split anyway. Embeddings are cached (small, reused).
    model = fit_edge_classifier(Zp, Za, split.train_pos, split.train_neg, feature, clf,
                                seed=split_seed(split), C=C, max_depth=max_depth)
    scorer = PairScorer(split.shape,
                        lambda pairs: model.predict_proba(edge_features(Zp, Za, pairs, feature))[:, 1])
    return scorer if lazy else scorer.toarray()
