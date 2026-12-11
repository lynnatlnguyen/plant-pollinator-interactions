# Plant–Pollinator Link Prediction

ELEC 573 project. We ask whether Node2Vec embeddings
recover masked plant–pollinator interactions better than simple bipartite heuristics, and how
the answer depends on network structure (size, connectance, nestedness, modularity).

All results are interpreted as **recovery of masked recorded links**, not discovery of
true unobserved interactions.

## Status

| Stage | Status |
|---|---|
| Data loading, filtering, descriptors, EDA | Done |
| Leakage-safe split + negative sampling | Done |
| Path-based heuristics (L3 family) + preferential attachment | Done |
| Degree-matched negatives | Done |
| Results split by length-3 path (has / no L3 path) | Done |
| Low-rank SVD baseline, PA + L3 hybrid (tuned on validation) | Done |
| Paired Wilcoxon tests (per network and per study) | Done |
| Node2Vec + classifiers, tuning on validation | Done (src/node2vec.py, registered in src/node2vec_methods.py) |
| Structural analysis of all methods | Done (baselines via src.analysis, Node2Vec via src.n2v_structure) |

## Pipeline

```
Web of Life matrices
      │  binarize, drop empty rows/cols, filter small networks
      ▼
Network descriptors ── size, connectance, NODF, modularity
      │
      ▼
Per-network edge split ── positives → train / val / test (70/10/20)
      │                    every species keeps >= 1 train edge
      ▼
Negative sampling ─────── disjoint non-edge sets for train / val / test
      │                    drawn from non-edges of the FULL network
      │                    negatives are labels only, never added to any graph
      ▼
Training graph ────────── train positive edges ONLY
      │
      ├──► Heuristics: L3, normalized L3, RA3, AA3 (length-3 paths),
      │                preferential attachment
      │
      └──► Node2Vec (train graph) → edge features (Hadamard, concat, L1, L2)
                 → LogReg / RandomForest (train pos + train neg)
                 → plus raw embedding dot-product score
      ▼
Tuning ────────────────── d, walk length, edge feature fixed on 15 networks (VAL only); p/q, SVD rank, hybrid weight tuned per split on VAL only
      ▼
Final test ────────────── score TEST once: ROC-AUC, Average Precision
      │                    5 seeds × all networks → mean ± std
      ▼
Analysis ──────────────── performance vs. connectance / nestedness / size / modularity
```

Why length-3 paths: in a bipartite graph a plant and a pollinator share no common neighbors,
so common-neighbor-style scores are always zero. The shortest connection between a plant and a
pollinator is a path of length 3 (plant → pollinator → plant → pollinator).

## Data

Plant–pollinator networks from the [Web of Life](https://www.web-of-life.es/) database,
stored as `data/raw/M_PL_*.csv` (174 networks; plants are rows, pollinators are columns).
The raw files have no header row and no species labels, so every row and column is read as
data. Interaction weights are binarized (any positive value → 1). Networks are kept only if
they have at least 10 plants, 10 pollinators and 50 links; 100 networks pass the filter
(see `results/filter_log.csv`).

Modularity uses seeded Louvain from networkx, whose output varies slightly between networkx
versions. The committed descriptors were computed with networkx 3.7.

## Layout

```
data/raw/           Web of Life CSVs
data/processed/     binarized, filtered matrices (written by src.descriptors)
src/
  data.py           load, binarize, filter networks
  descriptors.py    size, connectance, NODF, modularity → results/network_descriptors.csv
  eda.py            descriptor summary, correlations, histograms
  split.py          leakage-safe edge split, negative sampling, leakage checks
  heuristics.py     L3, normalized L3, RA3, AA3, preferential attachment
  methods.py        shared method interface + registry (heuristics, SVD, hybrid)
  evaluate.py       final benchmark: methods × networks × seeds × negative schemes
  analysis.py       summary tables, Wilcoxon tests, structure correlations
  run_heuristics.py progress-report run (uniform negatives, heuristics only)
  plot_gap.py       PA vs. normalized L3 gap against connectance / nestedness
  node2vec.py          biased walks, skip-gram embeddings, edge features, classifiers
  node2vec_methods.py  registers N2V_dot, N2V_LR, N2V_RF (reads results/node2vec_choice.json)
  tune_node2vec.py     stage 1 tuning: d, walk length, edge feature on 15 networks
  time_node2vec.py     timing of walks, skip-gram and classifier fits per network
  test_node2vec.py     8 unit tests (walks, p/q ratio, no leakage, reproducibility)
  n2v_pa_correlation.py correlation of Node2Vec scores with k_u * k_v on test pairs
  n2v_structure.py     Node2Vec gap to the baselines vs. network descriptors
notebooks/          exploration
results/            CSV outputs
figures/            PNG figures
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

From the repo root, in this order:

```bash
python -m src.descriptors      # filter networks, compute descriptors
python -m src.eda              # descriptor summary + figures
python -m src.run_heuristics   # heuristic baselines → results/heuristics_*.csv
python -m src.plot_gap         # figures/gap_vs_structure.png

# final benchmark (about 15 s for all baselines on 8 cores)
python -m src.evaluate         # → results/raw/<method>.csv, results/raw/splits.csv
python -m src.analysis         # → results/final/*.csv
```

`src.evaluate` takes `--methods`, `--schemes`, `--seeds`, `--networks`, `--workers` and
`--out`, e.g. `python -m src.evaluate --methods SVD --networks M_PL_001 --seeds 0
--out results/scratch` for a quick test.

`src/methods.py` must end with `import src.node2vec_methods  # noqa: F401,E402`, which
registers the Node2Vec methods (already in the repo). Node2Vec, in this order:

```bash
# about 8 minutes for tuning, then about 1 hour for the final run on 8 cores
python -m src.test_node2vec                  # 8 tests, should print "8 tests passed"
python -m src.tune_node2vec                  # → results/node2vec_choice.json (d=64, length 40, concat)
python -m src.evaluate --methods N2V_dot N2V_LR N2V_RF   # → results/raw/N2V_*.csv
python -m src.analysis                       # adds Node2Vec to results/final/*
python -m src.n2v_pa_correlation             # → results/final/n2v_pa_correlation*.csv
python -m src.n2v_structure                  # → results/final/n2v_structure_*.csv, n2v_gaps.csv
```

`results/node2vec_choice.json` is committed, so `src.evaluate` runs without repeating the
tuning. Without it, `src.node2vec_methods` falls back to provisional settings. The gensim
warning `Exception ignored in 'our_dot_float'` seen on some machines is harmless:
embeddings were identical on two machines.

## Final benchmark design

**Negative schemes** (`split_edges(..., negatives=...)`). The positive split depends only on
the seed, so both schemes share identical positives and are paired.

- `uniform`: non-edges drawn uniformly (the progress-report protocol).
- `degree_matched`: each positive (u, v) is paired with an unused non-edge whose
  *training-graph* degree product k_u·k_v is closest (exact when possible). That is exactly
  what preferential attachment scores, so PA falls to chance where matching succeeds.
  Matching is imperfect in dense networks, where almost every generalist–generalist pair is
  already an interaction; `results/raw/splits.csv` records the log degree-product gap per
  split, and `results/final/summary_well_matched.csv` repeats the summary on splits with
  |gap| < 0.05 (204 of 500).

**Subsets.** Every test result is reported for `all` pairs and separately for pairs with
(`has_L3`) and without (`no_L3`) a length-3 path in the training graph. L3-family scores are
0 for every `no_L3` pair, so their AUC there is exactly 0.5 by construction. A (network,
seed) counts for a subset only if it has ≥ 3 positives and ≥ 3 negatives in it.

**Tuning.** Methods with a config grid are tuned on validation ROC-AUC (subset `all`), then
scored once on test. SVD: rank k ∈ {1, 2, 4, 8, 16, 32}. Hybrid: α·rank(PA) +
(1−α)·rank(normalized L3), α ∈ {0, 0.1, …, 1}.

**Statistics.** Paired Wilcoxon signed-rank tests of each method against PA and normalized
L3, on seed-averaged per-network AUC and again after averaging networks within each study
(100 networks come from 59 studies), Holm-corrected within each scheme × subset × level.

### Adding a method

A method is a score function plus a config grid, registered in `src/methods.py`:

```python
def node2vec_lr_score(split, p, q, d, walk_length):
    A = split.train_matrix()        # train graph ONLY
    # may also use split.train_pos / split.train_neg to fit a classifier;
    # must NOT touch split.val_* or split.test_*
    ...
    return S                        # array of shape split.shape: a score for every pair

register(Method("Node2Vec_LR", node2vec_lr_score,
                [{"p": p, "q": q, "d": 32, "walk_length": 20} for p in ... for q in ...]))
```
Node2Vec is registered this way in `src/node2vec_methods.py` (as `N2V_dot`, `N2V_LR` and `N2V_RF`).

Then `python -m src.evaluate --methods Node2Vec_LR` writes `results/raw/Node2Vec_LR.csv`
and `python -m src.analysis` includes it in every table and test. Use
`methods.memo(split, key, fn)` to cache work shared across configs (e.g. walks for one
(p, q) reused across classifier settings). Every file in `results/raw/` uses this schema:

| column | meaning |
|---|---|
| network, seed | network ID and split seed |
| neg_scheme | `uniform` or `degree_matched` |
| method, config | method name and JSON of the validation-selected config |
| split | `val` or `test` |
| subset | `all`, `has_L3`, `no_L3` |
| roc_auc, ap | metrics (NaN if the subset lacks positives or negatives) |
| n_pos, n_neg | pairs in that subset |

## Preliminary results

Test ROC-AUC and average precision across 100 networks (each averaged over 5 seeds):

| Method | ROC-AUC | AP |
|---|---|---|
| L3 | 0.710 ± 0.091 | 0.709 ± 0.088 |
| Normalized L3 | 0.723 ± 0.095 | 0.741 ± 0.088 |
| RA3 | 0.724 ± 0.096 | 0.741 ± 0.089 |
| AA3 | 0.722 ± 0.095 | 0.740 ± 0.088 |
| Preferential attachment | **0.799 ± 0.061** | **0.794 ± 0.058** |

- **Preferential attachment wins on 81 of 100 networks.** Under uniform negative sampling,
  held-out interactions mostly involve generalists, so degree alone is a strong signal.
- **Path-based scores close the gap in denser and more nested networks** (Spearman
  ρ = −0.34 with connectance, p < 0.001; ρ = −0.30 with NODF, p = 0.003).
- **The gap is larger in more modular networks** (ρ = 0.63, p < 0.001). Modularity is
  strongly correlated with connectance (ρ = −0.72) and NODF (ρ = −0.75), so this is not
  separable from the density effect yet.
- **This section is the progress-report snapshot.** The final results, with degree-matched
  negatives and Node2Vec, are below.

## Final-benchmark results (baselines)

Test ROC-AUC, mean ± std across networks (seed-averaged), from `results/final/summary.csv`:

| Method | Uniform, all | Degree-matched, all | Degree-matched, has L3 | Uniform, no L3 |
|---|---|---|---|---|
| L3 | 0.710 ± 0.091 | 0.567 ± 0.060 | 0.562 ± 0.065 | 0.500 |
| Normalized L3 | 0.723 ± 0.095 | 0.577 ± 0.062 | 0.589 ± 0.073 | 0.500 |
| RA3 | 0.724 ± 0.096 | **0.583 ± 0.065** | **0.597 ± 0.074** | 0.500 |
| AA3 | 0.722 ± 0.095 | 0.577 ± 0.061 | 0.588 ± 0.071 | 0.500 |
| PA | **0.799 ± 0.061** | 0.541 ± 0.060 | 0.542 ± 0.077 | **0.740 ± 0.104** |
| SVD (tuned k) | 0.689 ± 0.100 | 0.551 ± 0.063 | 0.543 ± 0.074 | 0.545 ± 0.090 |
| Hybrid PA + L3 | 0.796 ± 0.062 | 0.572 ± 0.059 | 0.577 ± 0.070 | 0.732 ± 0.104 |

RA3 is the best baseline under degree matching; Node2Vec (RF) is higher still (0.610), see below.

- **Uniform negatives reproduce the progress report exactly** (same splits and scores).
- **With degree-matched negatives the ranking flips:** every L3 variant beats PA
  (RA3 +0.042 AUC, 83 of 100 networks; still significant per study, 53 of 59, Holm
  p < 0.001). Recorded structure beyond degree exists, but it is a weak signal (AUC ≈ 0.58).
- **PA's residual 0.541 is a matching artefact:** its AUC tracks the leftover degree gap
  (Spearman ρ = 0.95). On well-matched splits PA is 0.505 ± 0.008 and RA3 is 0.563 (65
  networks).
- **Pairs without a length-3 path** (≈ 25% of test positives) are recovered only through
  degree: PA gets 0.74 under uniform negatives, but no path score, SVD or PA beats chance on
  them under degree matching (SVD 0.50, PA 0.47); Node2Vec with a random forest is the
  exception (0.563, see the Node2Vec section).
- **SVD does not beat PA or L3.** Low ranks work best (k = 1 has the best mean val AUC);
  high ranks reproduce the training matrix and score held-out pairs like non-edges. Small
  validation sets make rank selection noisy.
- **The hybrid ties PA** under uniform negatives and does not beat the L3 family under
  degree matching: validation sets are too small to tune α reliably.
- **Caution for structure correlations under degree matching:** matching is worse in dense,
  nested networks, so PA's AUC there rises with NODF (ρ = 0.88), and every "gap to PA" in
  `structure_spearman.csv` inherits that artefact. Prefer each method's own AUC, or the
  well-matched subset, for structure claims.

## Node2Vec

**Method.** Walks run on the training graph only (10 per node). In a bipartite graph the walk
depends on p and q only through p/q, so the nine pairs in {0.25, 1, 4}² give five distinct
walks; we search one pair per ratio: (1,1), (0.25,1), (4,1), (0.25,4), (4,0.25). Embeddings
come from gensim skip-gram with negative sampling (window 10, 5 negatives, 5 epochs, one
worker and fixed seeds, so results are reproducible). Scores: `N2V_dot` (dot product, no
labels), `N2V_LR` (logistic regression, standardized features, C = 1) and `N2V_RF` (random
forest, 100 trees), both fit on training positives and negatives only.

**Tuning.** Stage 1 (`src.tune_node2vec`): d ∈ {16, 32, 64}, walk length ∈ {10, 20, 40}, all
four edge features, both classifiers, on 15 representative networks (k-means on standardized
log size, connectance, NODF, modularity; networks above 800 species excluded), seeds 0 to 2,
both schemes, validation ROC-AUC only. It selected d = 64, length 40 and concatenation for
both classifiers. Stage 2 (inside `src.evaluate`): p/q chosen per network, seed and scheme on
validation; the test set is scored once.

**Results** (test ROC-AUC, mean ± std across networks, from `results/final/summary.csv`):

| Method | Uniform, all | Degree-matched, all | Degree-matched, has L3 | Degree-matched, no L3 |
|---|---|---|---|---|
| Node2Vec dot product | 0.496 ± 0.064 | 0.547 ± 0.060 | 0.543 ± 0.069 | 0.537 ± 0.091 |
| Node2Vec + LogReg (concat) | 0.754 ± 0.065 | 0.565 ± 0.074 | 0.572 ± 0.084 | 0.528 ± 0.121 |
| Node2Vec + RandomForest (concat) | 0.765 ± 0.068 | **0.610 ± 0.068** | **0.609 ± 0.080** | **0.563 ± 0.111** |

- **Degree-matched negatives: the random forest is the best method.** It beats RA3 by 0.028
  (75 of 100 networks, 45 of 59 studies, Holm p < 0.001) and PA by 0.070 (89 of 100
  networks). On pairs that have a length-3 path the margin over RA3 is 0.012 (63 of 100
  networks); most of the overall margin comes from pairs without a path, where RA3 is at 0.5.
  On the 65 networks with well-matched splits it is 0.595 versus 0.563 for RA3.
- **Pairs without a length-3 path:** the random forest is above 0.5 on 67 of 86 networks
  under degree matching (mean 0.563, Wilcoxon p < 0.001), where path scores sit at 0.5.
- **Uniform negatives: PA stays best** (0.799). Node2Vec RF is 0.034 below it (better on
  only 16 of 100 networks) but above the path scores and SVD. Its scores follow degree:
  Spearman correlation with k_u·k_v on test pairs is 0.73 (RF) and 0.76 (LR) under uniform
  negatives, about 0.1 under degree matching and negative (about −0.2) for the dot product
  (`results/final/n2v_pa_correlation_summary.csv`).
- **Selected p/q:** each of the five walks is chosen in 18 to 23% of splits, so the walk
  bias gives little systematic advantage here.
- **Structure:** the random forest's gap to the best baseline is unrelated to size,
  connectance, NODF and modularity (|ρ| ≤ 0.11, all p > 0.29;
  `results/final/n2v_structure_spearman.csv`). Logistic regression's gap narrows with
  nestedness (ρ = 0.31). These tests are exploratory and not corrected for multiple
  comparisons; descriptors are collinear, so `n2v_structure_joint.csv` gives a joint rank
  regression with study-level bootstrap intervals.
- **Comparison with RA3:** `src.analysis` tests against PA and normalized L3. For RA3, run
  `python -c "import src.analysis as a; a.REFERENCES=['RA3']; t=a.paired_tests(a.per_network(a.load_results())); print(t[t.method.str.startswith('N2V')].to_string(index=False))"`.