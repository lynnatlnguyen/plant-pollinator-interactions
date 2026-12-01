"""Final benchmark: every method x network x seed x negative scheme, with validation
tuning and results stratified by whether a pair has a length-3 path.

Run from the repo root:
    python -m src.evaluate                          # all methods, both schemes
    python -m src.evaluate --methods SVD Hybrid_PA_L3
    python -m src.evaluate --networks M_PL_001 M_PL_002 --seeds 0 --out results/scratch

Outputs (one file per method so methods can be run independently and in parallel):
    results/raw/<method>.csv           selected config, val + test, all subsets
    results/raw/<method>_val_grid.csv  val ROC-AUC/AP of every config (tuned methods only)
    results/raw/splits.csv             split statistics incl. degree-match quality

Results schema (shared by every method, including Node2Vec):
    network, seed, neg_scheme, method, config, split, subset, roc_auc, ap, n_pos, n_neg
      split  : "val" | "test"
      subset : "all" | "has_L3" | "no_L3"   (length-3 path in the TRAIN graph or not)
      config : JSON of the selected config ("{}" for parameter-free methods)
    roc_auc / ap are NaN when the subset lacks positives or negatives.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data import load_all
from src.heuristics import l3, score_pairs
from src.methods import METHODS
from src.split import NEGATIVE_SCHEMES, check_no_leakage, split_edges

SEEDS = [0, 1, 2, 3, 4]
SUBSETS = ("all", "has_L3", "no_L3")
OUT = Path("results/raw")


def metrics(s_pos, s_neg):
    if len(s_pos) == 0 or len(s_neg) == 0:
        return np.nan, np.nan
    y = np.r_[np.ones(len(s_pos)), np.zeros(len(s_neg))]
    s = np.r_[s_pos, s_neg]
    return roc_auc_score(y, s), average_precision_score(y, s)


def subset_masks(has_path):
    return {"all": np.ones_like(has_path, dtype=bool), "has_L3": has_path, "no_L3": ~has_path}


def evaluate_split(s, method_names):
    """Tune each method on val (subset "all"), then score val and test once."""
    A = s.train_matrix()
    L3 = l3(A)
    pairs = {"val": (s.val_pos, s.val_neg), "test": (s.test_pos, s.test_neg)}
    masks = {sp: (subset_masks(score_pairs(L3, P) > 0), subset_masks(score_pairs(L3, N) > 0))
             for sp, (P, N) in pairs.items()}

    rows, grid_rows = [], []
    for name in method_names:
        m = METHODS[name]
        best = None
        for cfg in m.grid:
            S = m.score(s, **cfg)
            auc, ap = metrics(score_pairs(S, s.val_pos), score_pairs(S, s.val_neg))
            if len(m.grid) > 1:
                grid_rows.append({"method": name, "config": json.dumps(cfg),
                                  "roc_auc": auc, "ap": ap})
            if best is None or auc > best[0]:
                best = (auc, cfg, S)
        _, cfg, S = best
        for sp, (P, N) in pairs.items():
            sP, sN = score_pairs(S, P), score_pairs(S, N)
            mP, mN = masks[sp]
            for sub in SUBSETS:
                auc, ap = metrics(sP[mP[sub]], sN[mN[sub]])
                rows.append({"method": name, "config": json.dumps(cfg), "split": sp,
                             "subset": sub, "roc_auc": auc, "ap": ap,
                             "n_pos": int(mP[sub].sum()), "n_neg": int(mN[sub].sum())})

    tP, tN = masks["test"]
    path_info = {"test_pos_frac_has_L3": float(tP["has_L3"].mean()),
                 "test_neg_frac_has_L3": float(tN["has_L3"].mean())}
    return rows, grid_rows, path_info


def run_network(nid, B, method_names, schemes, seeds):
    rows, grid_rows, split_rows = [], [], []
    for scheme in schemes:
        for seed in seeds:
            s = split_edges(B, seed=seed, negatives=scheme)
            check_no_leakage(s, B)
            r, g, path_info = evaluate_split(s, method_names)
            key = {"network": nid, "seed": seed, "neg_scheme": scheme}
            rows += [{**key, **x} for x in r]
            grid_rows += [{**key, **x} for x in g]
            split_rows.append({**key, **{k: v for k, v in s.info.items() if k != "negatives"},
                               **path_info})
    return rows, grid_rows, split_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--schemes", nargs="+", default=list(NEGATIVE_SCHEMES))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--networks", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    unknown = set(args.methods) - set(METHODS)
    if unknown:
        raise SystemExit(f"unknown methods {unknown}; registered: {list(METHODS)}")

    kept, _ = load_all()
    if args.networks:
        kept = {k: kept[k] for k in args.networks}

    rows, grid_rows, split_rows = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(run_network, nid, B, args.methods, args.schemes, args.seeds)
                   for nid, B in kept.items()]
        for f in futures:
            r, g, sp = f.result()
            rows += r
            grid_rows += g
            split_rows += sp

    args.out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    cols = ["network", "seed", "neg_scheme", "method", "config", "split", "subset",
            "roc_auc", "ap", "n_pos", "n_neg"]
    for name, df in res.groupby("method"):
        df[cols].to_csv(args.out / f"{name}.csv", index=False)
    if grid_rows:
        grid = pd.DataFrame(grid_rows)
        for name, df in grid.groupby("method"):
            df.to_csv(args.out / f"{name}_val_grid.csv", index=False)
    pd.DataFrame(split_rows).to_csv(args.out / "splits.csv", index=False)

    test_all = res[(res.split == "test") & (res.subset == "all")]
    per_net = test_all.groupby(["neg_scheme", "method", "network"])[["roc_auc", "ap"]].mean()
    print(f"{len(kept)} networks x {len(args.seeds)} seeds x {len(args.schemes)} schemes")
    print(per_net.groupby(["neg_scheme", "method"]).agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
