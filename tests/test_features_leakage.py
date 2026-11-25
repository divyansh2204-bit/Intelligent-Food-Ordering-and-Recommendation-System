import numpy as np
import pandas as pd
import pytest

from foodrec.evaluation import build_eval_set
from foodrec.features import COLD_FEATURES, FEATURES, FeatureBuilder
from foodrec.history import History
from foodrec.config import Window
from foodrec.retrieval import CandidateGenerator, Request

SEG = {"new": [0, 0], "limited": [1, 2], "established": [3, 10**6]}


def feat_for(toy, gen, cid="c1", gh="u6sce"):
    req = [Request(cid, gh)]
    f = FeatureBuilder(gen).build(req, gen.generate(req))
    f["pid"] = toy["cat"].product_ids[f.item]
    return f.set_index("pid")


def test_feature_values(toy):
    f = feat_for(toy, toy["gen"])
    assert list(f.columns[2:2 + len(FEATURES)]) == FEATURES
    p1 = f.loc["p1"]
    assert p1.ui_count == 2 and p1.ui_days_since == 5 and p1.uv_count == 2
    assert p1.u_n_orders == 3 and p1.distance_km == 0 and p1.src_hist == 1
    assert p1.u_cuisine_share == pytest.approx(2 / 3)
    assert p1.i_pop_all == pytest.approx(np.log1p(2))


def test_new_user_features_have_no_history(toy):
    f = feat_for(toy, toy["gen"], "c3")
    assert (f.u_n_orders == 0).all() and (f.ui_count == 0).all() and (f.has_user_vec == 0).all()
    assert (f.emb_sim == 0).all() and f.u_mean_price.isna().all()
    assert set(COLD_FEATURES) <= set(FEATURES)


def test_history_ignores_future_rows(toy):
    h = toy["hist"]
    p1 = toy["cat"].pid2idx["p1"]
    assert h.item_orders[p1] == 2           # test-period orders of p1 (days 12, 13) are excluded
    assert h.n_orders("c3") == 0 and h.max_day_seen <= 10


def test_features_invariant_to_future_data(toy):
    """Appending arbitrary future interactions must not change any training-time feature."""
    inter = toy["inter"]
    future = inter[inter.split == "test"].copy()
    future = pd.concat([future.assign(order_id=future.order_id + 100 * k, day=20 + k, ts=future.ts + 86400 * (10 + k))
                        for k in range(5)])
    inter2 = pd.concat([inter, future], ignore_index=True)
    h2 = History(inter2, toy["cat"], 10, 5, 30)
    g2 = CandidateGenerator(toy["cat"], h2, toy["emb"], toy["gen"].index, toy["cfg"])
    a, b = feat_for(toy, toy["gen"]), feat_for(toy, g2)
    pd.testing.assert_frame_equal(a, b)


def test_eval_set_targets_and_overlap_guard(toy):
    w = Window("test", 10, 11, 14)
    es = build_eval_set(toy["inter"], toy["cat"], toy["hist"], w, SEG)
    pid = toy["cat"].product_ids
    t = {c: {pid[i] for i in s} for c, s in zip(es.users.customer_id, es.targets)}
    assert t == {"c1": {"p1"}, "c2": {"p6"}, "c3": {"p1"}}
    seg = dict(zip(es.users.customer_id, es.users.segment))
    assert seg == {"c1": "established", "c2": "limited", "c3": "new"}
    i = list(es.users.customer_id).index("c1"); j = list(es.users.customer_id).index("c2")
    assert {pid[x] for x in es.repeat_targets[i]} == {"p1"} and {pid[x] for x in es.new_targets[j]} == {"p6"}
    with pytest.raises(AssertionError):
        build_eval_set(toy["inter"], toy["cat"], toy["hist"], Window("bad", 10, 10, 14), SEG)
