"""Registers the Node2Vec methods with the shared benchmark (src.methods / src.evaluate).

src.evaluate looks methods up by name in src.methods.METHODS, and worker processes
re-import src.methods, so this module must be imported when src.methods is imported.
That takes ONE line at the bottom of src/methods.py:

    import src.node2vec_methods  # noqa: F401,E402  (registers the Node2Vec methods)

Methods (all use only the training graph and training positives/negatives):
    N2V_dot  score = z_u . z_v                       tuned per split: (p, q)
    N2V_LR   edge features -> logistic regression    tuned per split: (p, q)
    N2V_RF   edge features -> random forest          tuned per split: (p, q)

d, walk length and the edge feature come from results/node2vec_choice.json, written by
`python -m src.tune_node2vec` (A5 stage 1). Until that file exists, PROVISIONAL defaults
are used and every feature is searched, which is much slower.
"""
import json
from pathlib import Path

from src.methods import Method, register
from src.node2vec import FEATURES, n2v_classifier_score, n2v_dot_score

CHOICE_FILE = Path(__file__).resolve().parents[1] / "results" / "node2vec_choice.json"

if CHOICE_FILE.exists():
    _c = json.loads(CHOICE_FILE.read_text())
    DIM, WALK_LEN, NUM_WALKS = _c["dim"], _c["walk_length"], _c["num_walks"]
    FEATS = {"lr": [_c["feature_lr"]], "rf": [_c["feature_rf"]]}
else:  # provisional
    DIM, WALK_LEN, NUM_WALKS = 32, 20, 10
    FEATS = {"lr": list(FEATURES), "rf": list(FEATURES)}

# In a bipartite graph the walk depends on p and q only through p/q (see src/node2vec.py),
# so the 9 pairs p, q in {0.25, 1, 4}^2 give just 5 distinct walks. One pair per ratio,
# with the plain random walk (p = q = 1) first so that ties go to the simpler config.
PQ = [(1.0, 1.0), (0.25, 1.0), (4.0, 1.0), (0.25, 4.0), (4.0, 0.25)]  # p/q = 1, .25, 4, 1/16, 16


def _emb(p, q):
    return dict(p=p, q=q, dim=DIM, walk_length=WALK_LEN, num_walks=NUM_WALKS)


def _dot(split, p, q):
    return n2v_dot_score(split, **_emb(p, q))


def _lr(split, p, q, feature):
    return n2v_classifier_score(split, feature=feature, clf="lr", **_emb(p, q))


def _rf(split, p, q, feature):
    return n2v_classifier_score(split, feature=feature, clf="rf", **_emb(p, q))


register(Method("N2V_dot", _dot, [dict(p=p, q=q) for p, q in PQ]))
register(Method("N2V_LR", _lr, [dict(p=p, q=q, feature=f) for p, q in PQ for f in FEATS["lr"]]))
register(Method("N2V_RF", _rf, [dict(p=p, q=q, feature=f) for p, q in PQ for f in FEATS["rf"]]))
