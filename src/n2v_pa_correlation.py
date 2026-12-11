"""A7 sanity check: how much of Node2Vec's ranking is just degree?

For each network, seed and negative scheme, rebuild the split, rescore the test pairs with
the configuration that src.evaluate selected for each Node2Vec method (read from
results/raw/N2V_*.csv), and correlate (Spearman) the Node2Vec score with the preferential-
attachment score k_u * k_v, using degrees from the TRAINING graph only.

Three correlations per method, because pooling positives and negatives lets the labels
drive the number (PA separates the classes, so any good scorer correlates with it):
    rho_all  all test pairs (positives + negatives)
    rho_pos  test positives only
    rho_neg  test negatives only
Within-class correlations show whether the ranking itself follows degree.

Run from the repo root after src.evaluate has produced the N2V_* files:
    python -m src.n2v_pa_correlation
    python -m src.n2v_pa_correlation --raw results/scratch_eval --out results/scratch_a7

Writes (in --out, default results/final/):
    n2v_pa_correlation.csv          one row per network x seed x scheme x method
    n2v_pa_correlation_summary.csv  per scheme x method: mean/median over networks, share of
                                    networks with rho_all > 0.5, and the across-network Spearman
                                    between rho_all and (AUC_Node2Vec - AUC_PA)
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.data import load_all
from src.heuristics import score_pairs
from src.methods import METHODS
from src.split import check_no_leakage, split_edges

N2V = ["N2V_dot", "N2V_LR", "N2V_RF"]


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y)[0])


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])


def run_task(nid, B, seed, scheme, cfgs):
    s = split_edges(B, seed=seed, negatives=scheme)
    check_no_leakage(s, B)
    A = np.asarray(s.train_matrix())
    kp, ka = A.sum(1), A.sum(0)
    pa = lambda P: kp[P[:, 0]] * ka[P[:, 1]]
    pa_pos, pa_neg = pa(s.test_pos), pa(s.test_neg)
    rows = []
    for m, cfg in cfgs.items():
        S = METHODS[m].score(s, **cfg)
        sp, sn = score_pairs(S, s.test_pos), score_pairs(S, s.test_neg)
        rows.append({"network": nid, "seed": seed, "neg_scheme": scheme, "method": m,
                     "config": json.dumps(cfg),
                     "rho_all": rho(np.r_[sp, sn], np.r_[pa_pos, pa_neg]),
                     "rho_pos": rho(sp, pa_pos), "rho_neg": rho(sn, pa_neg),
                     "auc_n2v": auc(sp, sn), "auc_pa": auc(pa_pos, pa_neg),
                     "n_pos": len(sp), "n_neg": len(sn)})
    return rows


def selected_configs(raw):
    """{(network, seed, scheme): {method: config}} from the test rows of subset 'all'."""
    out = {}
    for m in N2V:
        f = raw / f"{m}.csv"
        if not f.exists():
            print(f"  (no {f}, skipping {m})")
            continue
        d = pd.read_csv(f)
        d = d[(d.split == "test") & (d.subset == "all")]
        for r in d.itertuples():
            out.setdefault((r.network, r.seed, r.neg_scheme), {})[m] = json.loads(r.config)
    return out


def summarize(df):
    # seed-average within network first, so every network counts once
    pn = (df.groupby(["neg_scheme", "method", "network"])
          [["rho_all", "rho_pos", "rho_neg", "auc_n2v", "auc_pa"]].mean().reset_index())
    rows = []
    for (scheme, m), d in pn.groupby(["neg_scheme", "method"]):
        gap = d.auc_n2v - d.auc_pa
        ok = d.rho_all.notna() & gap.notna()
        r_gap = spearmanr(d.rho_all[ok], gap[ok])[0] if ok.sum() > 3 else np.nan
        rows.append({"neg_scheme": scheme, "method": m, "n_networks": len(d),
                     "rho_all_mean": d.rho_all.mean(), "rho_all_median": d.rho_all.median(),
                     "share_rho_all_gt_0.5": (d.rho_all > 0.5).mean(),
                     "rho_pos_mean": d.rho_pos.mean(), "rho_neg_mean": d.rho_neg.mean(),
                     "auc_n2v_mean": d.auc_n2v.mean(), "auc_pa_mean": d.auc_pa.mean(),
                     "spearman_rho_all_vs_auc_gap": r_gap})
    return pd.DataFrame(rows).round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("results/raw"))
    ap.add_argument("--out", type=Path, default=Path("results/final"))
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfgs = selected_configs(args.raw)
    if not cfgs:
        raise SystemExit(f"no Node2Vec results in {args.raw}; run src.evaluate first")
    kept, _ = load_all()
    nets = sorted({k[0] for k in cfgs})
    print(f"{len(cfgs)} splits over {len(nets)} networks", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_task, n, kept[n], sd, sc, c) for (n, sd, sc), c in cfgs.items()]
        for i, f in enumerate(futs, 1):
            rows += f.result()
            if i % 100 == 0:
                print(f"  {i}/{len(futs)}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(args.out / "n2v_pa_correlation.csv", index=False)
    summ = summarize(df)
    summ.to_csv(args.out / "n2v_pa_correlation_summary.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\nSpearman correlation of Node2Vec score with k_u * k_v on test pairs "
          "(mean over networks)\n")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
