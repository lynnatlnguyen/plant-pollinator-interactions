"""Structural analysis for Node2Vec: does its gap to the baselines depend on network structure?

Reads results/raw/*.csv (any methods in the shared schema), takes per-network test ROC-AUC
(seed-averaged, subset 'all', via src.analysis.per_network), and for each negative scheme
and each Node2Vec method (names starting with N2V) forms three gaps:
    vs_best_baseline    Node2Vec minus the best baseline on THAT network (a conservative,
                        network-by-network oracle: the baseline is picked on test AUC)
    vs_top_baseline     Node2Vec minus the single baseline with the highest mean AUC in
                        that scheme (a fixed comparator, no per-network picking)
    vs_PA               Node2Vec minus preferential attachment
Baselines are all methods whose name does not start with N2V.

Each gap is related to the four descriptors (size, connectance, NODF, modularity):
  * Spearman rho per descriptor (the p-value treats networks as independent; see below)
  * a joint rank regression: ranks of the gap on ranks of all four descriptors, standardized
    coefficients. The descriptors are strongly correlated (connectance-NODF 0.87), so single
    correlations alone can mislead; VIFs are printed.
  * 95% confidence intervals from a cluster bootstrap that resamples STUDIES (M_PL_060_01,
    M_PL_060_02 ... share a study) with replacement, since networks from one study are not
    independent.

Run from the repo root after src.evaluate:
    python -m src.n2v_structure
    python -m src.n2v_structure --raw results/scratch_eval --out results/scratch_struct --boot 200

Writes (in --out, default results/final/):
    n2v_gaps.csv              per-network AUCs and gaps
    n2v_structure_spearman.csv   neg_scheme, method, gap, descriptor, rho, p, ci_lo, ci_hi, n
    n2v_structure_joint.csv      neg_scheme, method, gap, descriptor, beta, ci_lo, ci_hi, n, r2
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from src.analysis import STRUCTURE, load_results, per_network, study_of


def ranks(a):
    return np.apply_along_axis(rankdata, 0, a)


def fast_spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def rank_regression(X, y):
    """Standardized OLS coefficients of rank(y) on ranks of the columns of X; also R^2."""
    Z = ranks(X)
    Z = (Z - Z.mean(0)) / Z.std(0)
    r = rankdata(y)
    r = (r - r.mean()) / r.std()
    D = np.c_[np.ones(len(r)), Z]
    beta, *_ = np.linalg.lstsq(D, r, rcond=None)
    resid = r - D @ beta
    return beta[1:], 1 - resid @ resid / (r @ r)


def vif(X):
    Z = ranks(X)
    out = []
    for j in range(Z.shape[1]):
        others = np.c_[np.ones(len(Z)), np.delete(Z, j, axis=1)]
        b, *_ = np.linalg.lstsq(others, Z[:, j], rcond=None)
        res = Z[:, j] - others @ b
        out.append(1 / max(1e-12, (res @ res) / ((Z[:, j] - Z[:, j].mean()) ** 2).sum()))
    return out


def cluster_boot(df, y, cols, studies, n_boot, rng):
    """Bootstrap Spearman rhos and rank-regression betas, resampling studies."""
    groups = [np.where(studies == s)[0] for s in np.unique(studies)]
    rhos, betas = [], []
    Xall, yall = df[cols].to_numpy(float), y.to_numpy(float)
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        X, yy = Xall[idx], yall[idx]
        rhos.append([fast_spearman(X[:, j], yy) for j in range(len(cols))])
        try:
            betas.append(rank_regression(X, yy)[0])
        except np.linalg.LinAlgError:
            betas.append(np.full(len(cols), np.nan))
    return np.nanpercentile(rhos, [2.5, 97.5], axis=0), np.nanpercentile(betas, [2.5, 97.5], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("results/raw"))
    ap.add_argument("--out", type=Path, default=Path("results/final"))
    ap.add_argument("--desc", type=Path, default=Path("results/network_descriptors.csv"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import src.analysis as an
    an.RAW = args.raw  # load_results reads the module-level RAW path
    pn = per_network(load_results())
    pn = pn[pn.subset == "all"]
    desc = pd.read_csv(args.desc, index_col="network")
    rng = np.random.default_rng(args.seed)

    gap_rows, sp_rows, joint_rows = [], [], []
    for scheme, d in pn.groupby("neg_scheme"):
        wide = d.pivot(index="network", columns="method", values="roc_auc")
        n2v = [c for c in wide.columns if c.startswith("N2V")]
        base = [c for c in wide.columns if not c.startswith("N2V")]
        if not n2v or "PA" not in base:
            print(f"{scheme}: need Node2Vec and PA results, skipping")
            continue
        wide = wide.dropna(subset=base)
        top = wide[base].mean().idxmax()
        print(f"\n[{scheme}] baselines: {base}; best single baseline by mean AUC: {top}")
        for m in n2v:
            w = wide[wide[m].notna()]
            gaps = {"vs_best_baseline": w[m] - w[base].max(axis=1),
                    "vs_top_baseline": w[m] - w[top],
                    "vs_PA": w[m] - w["PA"]}
            D = desc.loc[w.index, STRUCTURE]
            studies = study_of(w.index.to_series()).to_numpy()
            if m == n2v[0]:
                print(f"  VIF (rank): " + ", ".join(f"{c} {v:.1f}" for c, v in zip(STRUCTURE, vif(D.to_numpy(float)))))
            for gname, g in gaps.items():
                gap_rows.append(pd.DataFrame({"neg_scheme": scheme, "method": m, "gap": gname,
                                              "network": w.index, "auc_n2v": w[m].to_numpy(),
                                              "gap_value": g.to_numpy()}))
                ci_r, ci_b = cluster_boot(D, g, STRUCTURE, studies, args.boot, rng)
                beta, r2 = rank_regression(D.to_numpy(float), g.to_numpy(float))
                for j, x in enumerate(STRUCTURE):
                    r, p = spearmanr(D[x], g)
                    sp_rows.append({"neg_scheme": scheme, "method": m, "gap": gname,
                                    "descriptor": x, "rho": r, "p": p,
                                    "ci_lo": ci_r[0, j], "ci_hi": ci_r[1, j], "n": len(w)})
                    joint_rows.append({"neg_scheme": scheme, "method": m, "gap": gname,
                                       "descriptor": x, "beta": beta[j], "ci_lo": ci_b[0, j],
                                       "ci_hi": ci_b[1, j], "n": len(w), "r2": r2})

    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(gap_rows).round(4).to_csv(args.out / "n2v_gaps.csv", index=False)
    sp = pd.DataFrame(sp_rows).round(3)
    jt = pd.DataFrame(joint_rows).round(3)
    sp.to_csv(args.out / "n2v_structure_spearman.csv", index=False)
    jt.to_csv(args.out / "n2v_structure_joint.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nSpearman rho of gap vs descriptor (95% cluster-bootstrap CI over studies)")
    print(sp.to_string(index=False))
    print("\nJoint rank regression, standardized coefficients (95% cluster-bootstrap CI)")
    print(jt.to_string(index=False))


if __name__ == "__main__":
    main()
