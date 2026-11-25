import numpy as np
import pandas as pd

from foodrec.features import CATEGORICAL, FeatureBuilder
from foodrec.ranking import Ranker, label_rows, sample_negatives, top_k_per_user
from foodrec.retrieval import Request


def test_sample_negatives():
    feat = pd.DataFrame({"row_user": [0] * 30 + [1] * 30, "item": list(range(30)) * 2})
    y = np.zeros(60, dtype=np.int8); y[[0, 1]] = 1           # user 0 has 2 positives, user 1 none
    keep = sample_negatives(feat, y, neg_per_pos=10, rng=np.random.default_rng(0))
    kept = feat.iloc[keep]
    assert set(kept.row_user) == {0}                          # users without positives dropped
    assert y[keep].sum() == 2 and len(keep) == 2 + 20


def test_top_k_and_labels():
    feat = pd.DataFrame({"row_user": [0, 0, 0, 1, 1], "item": [5, 6, 7, 5, 8]})
    scores = np.array([0.1, 0.9, 0.9, 0.3, 0.2])
    assert top_k_per_user(feat, scores, 2, 2) == [[6, 7], [5, 8]]  # ties keep pool order
    assert label_rows(feat, [{7}, {8}]).tolist() == [0, 0, 1, 0, 1]


def test_ranker_fit_score_save_load(toy, tmp_path):
    g = toy["gen"]
    reqs = [Request(c, "u6sce") for c in ["c1", "c2", "c3", "c4"]] * 30
    feat = FeatureBuilder(g).build(reqs, g.generate(reqs))
    y = (np.random.default_rng(0).random(len(feat)) < 0.3).astype(int)
    for kind in ["hgb", "logreg"]:
        r = Ranker(kind=kind, params={"max_iter": 20, "seed": 0} if kind == "hgb" else {}).fit(feat, y)
        s = r.score(feat)
        assert s.shape == (len(feat),) and ((s >= 0) & (s <= 1)).all()
        r.save(tmp_path / f"{kind}.joblib")
        r2 = Ranker.load(tmp_path / f"{kind}.joblib")
        assert np.allclose(r2.score(feat), s)
        if kind == "logreg":
            assert not set(CATEGORICAL) & set(r.features)
