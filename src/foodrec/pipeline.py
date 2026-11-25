"""Shared glue for scripts: load artifacts, build per-window context, run the two-stage system."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .coldstart import choose_strategy, uses_ranker
from .config import Config
from .data import load_processed
from .embeddings import load_embeddings, slug
from .evaluation import EvalSet
from .features import FeatureBuilder
from .history import Catalog, History
from .ranking import Ranker, top_k_per_user
from .retrieval import CandidateGenerator, build_index, load_index, save_index


def selected_embedding(cfg: Config) -> str:
    p = cfg.path("models_dir") / "selected_embedding.txt"
    return p.read_text(encoding="utf-8").strip() if p.exists() else cfg["embeddings"]["candidates"][0]


def index_path(cfg: Config, model_name: str):
    return cfg.path("models_dir") / f"faiss_{slug(model_name)}.index"


def get_index(cfg: Config, emb: np.ndarray, model_name: str):
    p = index_path(cfg, model_name)
    if p.exists():
        idx = load_index(p)
        if idx.ntotal == len(emb):
            return idx
    r = cfg["retrieval"]
    idx = build_index(emb, r["index_type"], r["ivf_nlist"], r["ivf_nprobe"])
    save_index(idx, p)
    return idx


@dataclass
class Assets:
    inter: object
    catalog: Catalog
    emb: np.ndarray
    index: object
    model_name: str


def load_assets(cfg: Config) -> Assets:
    inter, products, vendors = load_processed(cfg)
    cat = Catalog(products, vendors)
    name = selected_embedding(cfg)
    emb = load_embeddings(cfg, name, cat.product_ids)
    return Assets(inter, cat, emb, get_index(cfg, emb, name), name)


def window_generator(cfg: Config, a: Assets, window_name: str) -> CandidateGenerator:
    w = cfg.window(window_name)
    d = cfg["data"]
    hist = History(a.inter, a.catalog, w.history_end, d["recent_days"], d["recency_half_life_days"])
    return CandidateGenerator(a.catalog, hist, a.emb, a.index, cfg.raw)


def run_two_stage(gen: CandidateGenerator, ranker: Ranker, es: EvalSet, k: int, chunk: int = 4000):
    """Rank every user's candidate pool.

    Returns (recs, recs_ranker_only, pools):
      recs             - production behaviour: segment strategy from ``coldstart`` (new users without
                         preferences keep the local-popularity pool order; everyone else is ranked)
      recs_ranker_only - the learned ranker applied to every user (reported for transparency)
    """
    fb = FeatureBuilder(gen)
    reqs = es.requests
    n_orders = es.users.n_orders.to_numpy()
    recs, recs_all, pools_items = [], [], []
    for s in range(0, len(reqs), chunk):
        rq = reqs[s:s + chunk]
        pools = gen.generate(rq)
        feat = fb.build(rq, pools)
        ranked = top_k_per_user(feat, ranker.score(feat), len(rq), k)
        recs_all.extend(ranked)
        for j, (p, r) in enumerate(zip(pools, ranked)):
            strat = choose_strategy(int(n_orders[s + j]), rq[j].pref_vector is not None)
            recs.append(r if uses_ranker(strat) else [int(i) for i in p.items[:k]])
        pools_items.extend(p.items for p in pools)
    return recs, recs_all, pools_items
