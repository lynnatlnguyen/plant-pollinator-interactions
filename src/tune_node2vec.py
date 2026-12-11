"""A5, stage 1: fix embedding dimension, walk length and edge feature on a small set of
representative networks, using VALIDATION ROC-AUC only. (Stage 2, tuning p/q per network,
happens inside src.evaluate through the grids in src.node2vec_methods.)

Run from the repo root:
    python -m src.tune_node2vec                       # ~15 networks, seeds 0-2, both schemes
    python -m src.tune_node2vec --k 3 --seeds 0 --out results/scratch_tune   # quick trial

Networks: k-means on standardized (log size, connectance, NODF, modularity), one network
per cluster (the one nearest the centroid). Networks above --max-species are left out of
the tuning set to keep the cost down; they still get the chosen config afterwards.

Grid (p = q = 1): d in {16, 32, 64} x walk length in {10, 20, 40} x
    {dot product, LogReg, RandomForest} x {hadamard, concat, l1, l2} (for the classifiers).
Both negative schemes are used, and the choice maximizes validation AUC averaged over
them, so one config serves both final evaluations.

Selection: for each (d, L), take the best feature per classifier and average the two
classifiers; pick the best (d, L), preferring the cheaper config (shorter walks, then
smaller d) within --tol of the best. Then pick the feature per classifier at that (d, L).

Outputs (in --out, default results/):
    node2vec_tuning_grid.csv     every val AUC (network, seed, scheme, d, L, clf, feature)
    node2vec_tuning_summary.csv  mean val AUC per config (mean over seeds, then networks)
    node2vec_choice.json         chosen config; src.node2vec_methods reads it from results/
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

from src.data import load_all
from src.heuristics import score_pairs
from src.node2vec import FEATURES, n2v_classifier_score, n2v_dot_score
from src.split import NEGATIVE_SCHEMES, check_no_leakage, split_edges

DIMS = (16, 32, 64)
WALK_LENS = (10, 20, 40)
NUM_WALKS = 10


def pick_networks(desc, k, max_species, seed=0):
    d = desc[desc["size"] <= max_species]
    X = np.c_[np.log(d["size"]), d["connectance"], d["NODF"], d["modularity"]]
    X = (X - X.mean(0)) / X.std(0)
    km = KMeans(k, n_init=10, random_state=seed).fit(X)
    picks = []
    for c in range(k):
        idx = np.where(km.labels_ == c)[0]
        dist = ((X[idx] - km.cluster_centers_[c]) ** 2).sum(1)
        picks.append(d.index[idx[dist.argmin()]])
    return sorted(picks)


def val_auc(S, s):
    y = np.r_[np.ones(len(s.val_pos)), np.zeros(len(s.val_neg))]
    sc = np.r_[score_pairs(S, s.val_pos), score_pairs(S, s.val_neg)]
    return roc_auc_score(y, sc)


def run_task(nid, B, seed, scheme):
    """One split: every (d, L, classifier, feature). Embeddings are reused across
    classifiers and features through the split's cache. Never touches test edges."""
    s = split_edges(B, seed=seed, negatives=scheme)
    check_no_leakage(s, B)
    key = {"network": nid, "seed": seed, "scheme": scheme}
    rows = []
    for d, L in product(DIMS, WALK_LENS):
        emb = dict(p=1.0, q=1.0, dim=d, walk_length=L, num_walks=NUM_WALKS)
        rows.append({**key, "dim": d, "walk_length": L, "clf": "dot", "feature": "",
                     "val_auc": val_auc(n2v_dot_score(s, **emb), s)})
        for clf, f in product(("lr", "rf"), FEATURES):
            S = n2v_classifier_score(s, feature=f, clf=clf, **emb)
            rows.append({**key, "dim": d, "walk_length": L, "clf": clf, "feature": f,
                         "val_auc": val_auc(S, s)})
    return rows


def summarize(grid):
    per_net = grid.groupby(["scheme", "dim", "walk_length", "clf", "feature", "network"]).val_auc.mean()
    tab = per_net.groupby(["dim", "walk_length", "clf", "feature", "scheme"]).mean().unstack("scheme")
    tab["mean"] = tab.mean(axis=1)
    return tab


def choose(tab, tol):
    sup = tab[tab.index.get_level_values("clf").isin(["lr", "rf"])]
    best = sup["mean"].groupby(level=["dim", "walk_length", "clf"]).max().unstack("clf")
    score = best.mean(axis=1)
    near = score[score >= score.max() - tol]
    d, L = sorted(near.index, key=lambda t: (t[1], t[0]))[0]
    feats = {clf: sup.xs((d, L, clf))["mean"].idxmax() for clf in ("lr", "rf")}
    return d, L, feats, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--max-species", type=int, default=800)
    ap.add_argument("--tol", type=float, default=0.002)
    ap.add_argument("--networks", nargs="+", default=None, help="override the k-means choice")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    kept, _ = load_all()
    desc = pd.read_csv("results/network_descriptors.csv", index_col=0)
    nets = args.networks or pick_networks(desc, args.k, args.max_species)
    print(f"tuning networks ({len(nets)}): {nets}", flush=True)

    t0, rows = perf_counter(), []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_task, n, kept[n], sd, sc)
                for n in nets for sd in args.seeds for sc in NEGATIVE_SCHEMES]
        for i, f in enumerate(futs, 1):
            rows += f.result()
            if i % 10 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} splits done, {perf_counter() - t0:.0f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(args.out / "node2vec_tuning_grid.csv", index=False)
    tab = summarize(grid)
    tab.round(4).to_csv(args.out / "node2vec_tuning_summary.csv")
    d, L, feats, score = choose(tab, args.tol)

    print("\nValidation ROC-AUC by (d, walk length): best feature per classifier, averaged over "
          "LogReg and RF,\nmean over networks, seeds and both negative schemes")
    print(score.unstack("walk_length").round(4))
    print("\nBy classifier at the chosen (d, L):")
    print(tab.xs((d, L), level=("dim", "walk_length")).round(4))
    choice = {"dim": int(d), "walk_length": int(L), "num_walks": NUM_WALKS,
              "feature_lr": feats["lr"], "feature_rf": feats["rf"],
              "tuning_networks": list(nets), "seeds": args.seeds, "tol": args.tol,
              "mean_val_auc": float(score.loc[(d, L)])}
    (args.out / "node2vec_choice.json").write_text(json.dumps(choice, indent=2))
    print(f"\nChosen: d={d}, walk length={L}, LogReg feature={feats['lr']}, RF feature={feats['rf']}")
    print(f"Wrote {args.out}/node2vec_choice.json")


if __name__ == "__main__":
    main()
