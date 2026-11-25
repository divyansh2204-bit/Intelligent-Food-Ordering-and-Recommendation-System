"""Integration tests on the REAL processed DHRD data and trained artifacts (skipped if not built)."""
import numpy as np
import pytest
from sqlalchemy.orm import Session

from conftest import requires_artifacts, requires_data
from foodrec import baselines, db
from foodrec.config import load_config
from foodrec.data import load_processed
from foodrec.evaluation import build_eval_set, score_system
from foodrec.ranking import Ranker

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@requires_data
def test_official_split_has_no_temporal_leakage(cfg):
    inter, products, _ = load_processed(cfg)
    tr, te = inter[inter.split == "train"], inter[inter.split == "test"]
    assert tr.day.max() == cfg["data"]["official_train_end_day"] < te.day.min()
    assert not set(tr.order_id) & set(te.order_id)
    # internal windows never reach into the official test period
    for name in ["ranker_train", "validation"]:
        w = cfg.window(name)
        assert w.history_end < w.target_start and w.target_end <= cfg["data"]["official_train_end_day"]
    assert products.product_id.is_unique


@pytest.fixture(scope="module")
def rec(cfg):
    from foodrec.recommender import Recommender
    return Recommender.load(cfg)


@requires_artifacts
def test_ranker_trained_only_on_train_period(cfg):
    r = Ranker.load(cfg.path("models_dir") / "ranker.joblib")
    test_start = cfg.window("test").target_start
    assert all(w["target_end"] < test_start for w in r.meta["windows"].values())


@requires_artifacts
def test_recommendations_respect_constraints(rec, cfg):
    from foodrec.recommender import Prefs
    radius = cfg["retrieval"]["feasibility_km"]
    for u in rec.demo_users(cfg):
        df, strat = rec.recommend(u["customer_id"], u["geohash"], Prefs(), k=10)
        assert 0 < len(df) <= 10 and df.product_id.is_unique
        assert df.product_id.isin(rec.cat.product_ids).all()      # recommendable items only
        assert (df.distance_km <= radius + 1e-6).all()
        assert df.score.is_monotonic_decreasing
        if u["n_orders"] == 0:
            assert strat == "new_user_popularity"
            assert not any("ordered" in r or "often" in r or "Similar" in r for rs in df.reasons for r in rs)
    gh = rec.demo_users(cfg)[1]["geohash"]
    df, strat = rec.recommend("guest-new-user", gh, Prefs(("thai",), True, 0.5, 5.0), k=10)
    assert strat == "new_user_preferences"
    assert (df.cuisine == "thai").all() and (df.relative_price <= 0.5).all() and (df.distance_km <= 5.0).all()


@requires_artifacts
def test_new_items_and_similar(rec, cfg):
    u = rec.demo_users(cfg)[1]
    new = rec.new_items(u["customer_id"], u["geohash"], k=5)
    assert (new.orders_in_data == 0).all()
    pid = rec.cat.product_ids[0]
    assert pid not in set(rec.similar_items(pid, u["geohash"], k=5).product_id)


@requires_artifacts
def test_simulated_orders_do_not_change_recommendations(rec, cfg, tmp_path):
    from foodrec.recommender import Prefs
    u = rec.demo_users(cfg)[1]
    before, _ = rec.recommend(u["customer_id"], u["geohash"], Prefs(), k=10)
    eng = db.make_engine(tmp_path / "t.db")
    db.create_schema(eng)
    inter, products, vendors = load_processed(cfg)
    small = inter[inter.customer_id == u["customer_id"]]
    db.load_dataset(eng, small, products, vendors)
    with Session(eng) as s:
        db.place_simulated_order(s, u["customer_id"], [{"product_id": p, "quantity": 3} for p in before.product_id[:3]])
    after, _ = rec.recommend(u["customer_id"], u["geohash"], Prefs(), k=10)
    assert before.product_id.tolist() == after.product_id.tolist()


@requires_artifacts
def test_pipeline_end_to_end_small(cfg):
    from foodrec.pipeline import load_assets, run_two_stage, window_generator
    a = load_assets(cfg)
    gen = window_generator(cfg, a, "test")
    es = build_eval_set(a.inter, a.catalog, gen.hist, cfg.window("test"), cfg["segments"], max_users=400)
    ranker = Ranker.load(cfg.path("models_dir") / "ranker.joblib")
    recs, recs_all, pools = run_two_stage(gen, ranker, es, 10)
    m = score_system(es, recs, [10], pools)
    for k in ["precision@10", "recall@10", "ndcg@10", "mrr@10", "candidate_recall"]:
        v = np.nanmean(m[k])
        assert 0 <= v <= 1
    assert np.nanmean(m["candidate_recall"]) >= np.nanmean(m["recall@10"])  # ranking cannot exceed its pool
    pool_sets = [set(map(int, p)) for p in pools]
    assert all(set(r) <= p for r, p in zip(recs_all, pool_sets))
    # new users follow the popularity strategy == popularity baseline
    pop = baselines.popularity(gen, es.requests, 10)
    for r, p, n in zip(recs, pop, es.users.n_orders):
        if n == 0:
            assert r == p
