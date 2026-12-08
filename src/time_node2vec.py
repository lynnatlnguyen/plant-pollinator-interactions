"""A4: how long does Node2Vec take, and is the full grid feasible?

Run from the repo root (data/raw/ must be present):
    python -m src.time_node2vec                       # largest, median, smallest network
    python -m src.time_node2vec --networks M_PL_062   # just the 1500-species network
    python -m src.time_node2vec --all                 # time one config on every network

Times one split (seed 0, uniform negatives) and breaks the cost into walks, skip-gram,
classifier fit and scoring of the held-out pairs. Then prints the cost of the full grid.
Timings depend on your machine, so run this on the machine that will run the grid.
"""
import argparse
from time import perf_counter

import numpy as np
import pandas as pd

from src.data import load_all
from src.node2vec import (PairScorer, biased_walks, edge_features, fit_edge_classifier,
                          split_seed, train_embeddings)
from src.split import split_edges

CORNERS = [(16, 10), (32, 20), (64, 40)]  # (embedding dim, walk length)


def clock(fn):
    t = perf_counter()
    out = fn()
    return out, perf_counter() - t


def time_network(B, dim, walk_length, p=1.0, q=1.0, num_walks=10, epochs=5, seed=0):
    s = split_edges(B, seed=seed)
    A, n_p = s.train_matrix(), B.shape[0]
    sd = split_seed(s)
    W, t_walk = clock(lambda: biased_walks(A, p, q, walk_length, num_walks, sd))
    Z, t_sg = clock(lambda: train_embeddings(W, sum(B.shape), dim, epochs=epochs, seed=sd))
    Zp, Za = Z[:n_p], Z[n_p:]
    held = np.vstack([s.val_pos, s.val_neg, s.test_pos, s.test_neg])
    out = {"walks_s": t_walk, "skipgram_s": t_sg}
    for clf in ("lr", "rf"):
        model, t_fit = clock(lambda: fit_edge_classifier(Zp, Za, s.train_pos, s.train_neg,
                                                         "hadamard", clf, seed=sd))
        _, t_score = clock(lambda: model.predict_proba(edge_features(Zp, Za, held, "hadamard")))
        out[f"{clf}_fit_s"], out[f"{clf}_score_s"] = t_fit, t_score
    out["n_train_pos"], out["n_held_pairs"] = len(s.train_pos), len(held)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--networks", nargs="+")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--walk-length", type=int, default=20)
    args = ap.parse_args()

    kept, _ = load_all()
    size = pd.Series({k: sum(B.shape) for k, B in kept.items()}).sort_values()
    if args.all:
        names = list(size.index)
        corners = [(args.dim, args.walk_length)]
    else:
        names = args.networks or [size.index[-1], size.index[len(size) // 2], size.index[0]]
        corners = CORNERS

    rows = []
    for nid in names:
        for dim, L in corners:
            r = time_network(kept[nid], dim, L)
            rows.append({"network": nid, "species": size[nid], "dim": dim, "walk_len": L, **r})
            print(f"{nid} ({size[nid]} species) d={dim} L={L}: " +
                  ", ".join(f"{k}={v:.2f}" for k, v in r.items() if k.endswith("_s")), flush=True)
    df = pd.DataFrame(rows)
    if args.all:
        tot = df[["walks_s", "skipgram_s", "lr_fit_s", "lr_score_s", "rf_fit_s", "rf_score_s"]].sum()
        print(f"\nOne config, one split, all {len(df)} networks (seconds):\n{tot.round(1)}")
        df.to_csv("results/node2vec_timing_all.csv", index=False)


if __name__ == "__main__":
    main()
