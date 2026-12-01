"""Final-report tables from results/raw/*.csv (any method that follows the shared schema
in src.evaluate is picked up automatically, e.g. Node2Vec once it is run).

Run from the repo root after src.evaluate:
    python -m src.analysis

Writes to results/final/:
    summary.csv               test ROC-AUC / AP per scheme x subset x method
    summary_well_matched.csv  same, degree-matched splits with near-perfect matching only
    wilcoxon.csv              paired tests vs reference methods, per network and per study
    structure_spearman.csv    per-network performance (and gap to PA) vs descriptors
    match_quality.csv         how well negatives match positives on degree product
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

RAW = Path("results/raw")
OUT = Path("results/final")
DESCRIPTORS = Path("results/network_descriptors.csv")

MIN_PER_CLASS = 3          # a (network, seed) counts for a subset only with >= 3 pos and neg
REFERENCES = ["PA", "L3_norm"]
STRUCTURE = ["size", "connectance", "NODF", "modularity"]
WELL_MATCHED_GAP = 0.05    # |mean log degree-product gap| on the test split


def study_of(network):
    """M_PL_060_01 -> M_PL_060. Networks from one study are not independent."""
    return network.str.extract(r"^(M_PL_\d{3})")[0]


def load_results():
    files = [f for f in RAW.glob("*.csv")
             if f.name != "splits.csv" and not f.name.endswith("_val_grid.csv")]
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def per_network(res):
    """Average valid seeds within each network: one value per network/scheme/subset/method."""
    test = res[res.split == "test"].copy()
    valid = (test.n_pos >= MIN_PER_CLASS) & (test.n_neg >= MIN_PER_CLASS)
    test.loc[~valid, ["roc_auc", "ap"]] = np.nan
    return (test.groupby(["neg_scheme", "subset", "method", "network"])
            [["roc_auc", "ap"]].mean().dropna().reset_index())


def summarize(res):
    """Mean +- std across networks of seed-averaged test metrics. (Pooling comparisons
    across networks is deliberately avoided: weighting by n_pos * n_neg lets the largest
    network, M_PL_062, dominate every number.)"""
    pn = per_network(res)
    s = pn.groupby(["neg_scheme", "subset", "method"]).agg(
        auc_mean=("roc_auc", "mean"), auc_std=("roc_auc", "std"),
        ap_mean=("ap", "mean"), ap_std=("ap", "std"), n_networks=("network", "nunique"))
    pairs = (res[res.split == "test"].groupby(["neg_scheme", "subset", "method"])
             [["n_pos", "n_neg"]].sum().rename(columns=lambda c: f"total_{c}"))
    return s.join(pairs).round(3).reset_index()


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    order = np.argsort(p[ok])
    adj = np.minimum(1, np.maximum.accumulate(p[ok][order] * (ok.sum() - np.arange(ok.sum()))))
    vals = np.empty(ok.sum())
    vals[order] = adj
    out[ok] = vals
    return out


def paired_tests(pn):
    rows = []
    for (scheme, subset), df in pn.groupby(["neg_scheme", "subset"]):
        wide = df.pivot(index="network", columns="method", values="roc_auc")
        for level in ["network", "study"]:
            w = wide if level == "network" else wide.groupby(study_of(wide.index.to_series())).mean()
            family = []
            for ref in REFERENCES:
                if ref not in w:
                    continue
                for m in w.columns:
                    if m == ref:
                        continue
                    d = (w[m] - w[ref]).dropna()
                    if len(d) == 0:
                        continue
                    p = 1.0 if np.allclose(d, 0) else wilcoxon(d).pvalue
                    family.append({"neg_scheme": scheme, "subset": subset, "level": level,
                                   "method": m, "reference": ref, "n": len(d),
                                   "mean_diff": d.mean(), "median_diff": d.median(),
                                   "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
                                   "p": p})
            adj = holm([r["p"] for r in family])
            for r, a in zip(family, adj):
                r["p_holm"] = a
            rows += family
    return pd.DataFrame(rows).round(4)


def structure(pn, desc):
    rows = []
    allp = pn[pn.subset == "all"]
    for scheme, df in allp.groupby("neg_scheme"):
        wide = df.pivot(index="network", columns="method", values="roc_auc").join(desc)
        for m in [c for c in df.method.unique()]:
            targets = {"auc": wide[m]}
            if m != "PA" and "PA" in wide:
                targets["auc_minus_PA"] = wide[m] - wide["PA"]
            for tname, y in targets.items():
                for x in STRUCTURE:
                    ok = y.notna() & wide[x].notna()
                    rho, p = spearmanr(y[ok], wide.loc[ok, x])
                    rows.append({"neg_scheme": scheme, "method": m, "target": tname,
                                 "descriptor": x, "rho": rho, "p": p, "n": int(ok.sum())})
    return pd.DataFrame(rows).round(4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = load_results()
    splits = pd.read_csv(RAW / "splits.csv")
    desc = pd.read_csv(DESCRIPTORS, index_col="network")

    summary = summarize(res)
    summary.to_csv(OUT / "summary.csv", index=False)

    good = splits[(splits.neg_scheme == "degree_matched")
                  & (splits.logdp_gap_test.abs() < WELL_MATCHED_GAP)][["network", "seed"]]
    dm = res[res.neg_scheme == "degree_matched"].merge(good, on=["network", "seed"])
    summarize(dm).to_csv(OUT / "summary_well_matched.csv", index=False)

    gaps = ["logdp_gap_train", "logdp_gap_val", "logdp_gap_test"]
    mq = splits.groupby("neg_scheme")[gaps + ["test_pos_frac_has_L3", "test_neg_frac_has_L3"]]
    mq = mq.agg(["mean", "median", "max"]).round(3)
    mq.to_csv(OUT / "match_quality.csv")

    pn = per_network(res)
    tests = paired_tests(pn)
    tests.to_csv(OUT / "wilcoxon.csv", index=False)
    struct = structure(pn, desc)
    struct.to_csv(OUT / "structure_spearman.csv", index=False)

    pd.set_option("display.width", 160)
    show = ["auc_mean", "auc_std", "ap_mean", "ap_std", "n_networks"]
    for (scheme, subset), df in summary.groupby(["neg_scheme", "subset"]):
        print(f"\n== {scheme} / {subset} ==")
        print(df.set_index("method")[show].sort_values("auc_mean", ascending=False))
    print(f"\nwell-matched degree-matched splits: {len(good)} of "
          f"{(splits.neg_scheme == 'degree_matched').sum()}")
    t = tests[(tests.subset == "all") & (tests.reference == "PA")]
    print("\nvs PA (subset=all):")
    print(t[["neg_scheme", "level", "method", "mean_diff", "wins", "losses", "p_holm"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
