"""Serving-time recommender used by the Streamlit app (inference only, no training).

Loads pre-built artifacts from models/ (see scripts/09_build_serving_artifacts.py). The serving
history covers all real DHRD interactions (days 0-89). Orders placed in the app are simulated and
are NOT added to this history.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from .coldstart import DESCRIPTIONS, choose_strategy, uses_ranker
from .config import Config, load_config
from .embeddings import load_embeddings
from .explain import explain
from .features import FeatureBuilder
from .history import Catalog, History
from .pipeline import get_index, selected_embedding
from .ranking import Ranker
from .retrieval import SRC_FAISS, SRC_HIST, SRC_POP, SRC_VENDOR, CandidateGenerator, Request, faiss_search

GUEST_ID = "guest-new-user"


def serving_dir(cfg: Config):
    return cfg.path("models_dir") / "serving"


def cuisine_centroids(catalog: Catalog, history: History, emb: np.ndarray, top_n: int = 300) -> np.ndarray:
    """Per-cuisine preference vector: popularity-weighted mean embedding of that cuisine's top items."""
    out = np.zeros((len(catalog.cuisines), emb.shape[1]), dtype=np.float32)
    w_all = history.item_orders + 1.0
    for c in range(len(catalog.cuisines)):
        idx = np.flatnonzero(catalog.item_cuisine == c)
        if len(idx) == 0:
            continue
        idx = idx[np.argsort(-w_all[idx])[:top_n]]
        v = (emb[idx] * w_all[idx, None]).sum(0)
        out[c] = v / (np.linalg.norm(v) + 1e-12)
    return out


@dataclass
class Prefs:
    cuisines: tuple[str, ...] = ()
    strict_cuisine: bool = True
    max_relative_price: float | None = None
    max_distance_km: float | None = None

    @classmethod
    def from_dict(cls, d: dict | None) -> "Prefs":
        d = d or {}
        return cls(tuple(d.get("cuisines") or ()), bool(d.get("strict_cuisine", True)),
                   d.get("max_relative_price"), d.get("max_distance_km"))


class Recommender:
    def __init__(self, cfg: Config, catalog: Catalog, history: History, emb: np.ndarray, index, ranker: Ranker,
                 centroids: np.ndarray):
        self.cfg, self.cat, self.hist, self.emb, self.index, self.ranker = cfg, catalog, history, emb, index, ranker
        self.centroids = centroids
        self.gen = CandidateGenerator(catalog, history, emb, index, cfg.raw)
        self.fb = FeatureBuilder(self.gen)
        self.limited_max = cfg["segments"]["limited"][1]

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, cfg: Config | None = None) -> "Recommender":
        cfg = cfg or load_config()
        sd = serving_dir(cfg)
        catalog, history = joblib.load(sd / "catalog_history.joblib")
        name = selected_embedding(cfg)
        emb = load_embeddings(cfg, name, catalog.product_ids)
        index = get_index(cfg, emb, name)
        ranker = Ranker.load(cfg.path("models_dir") / "ranker.joblib")
        centroids = np.load(sd / "cuisine_centroids.npy")
        return cls(cfg, catalog, history, emb, index, ranker, centroids)

    @staticmethod
    def demo_users(cfg: Config | None = None) -> list[dict]:
        cfg = cfg or load_config()
        return json.loads((serving_dir(cfg) / "demo_users.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ helpers
    def n_orders(self, customer_id: str) -> int:
        return self.hist.n_orders(customer_id)

    def strategy(self, customer_id: str, prefs: Prefs) -> str:
        return choose_strategy(self.n_orders(customer_id), bool(prefs.cuisines), self.limited_max)

    def pref_vector(self, prefs: Prefs) -> np.ndarray | None:
        ids = [self.cat.cuisine2idx[c] for c in prefs.cuisines if c in self.cat.cuisine2idx]
        if not ids:
            return None
        v = self.centroids[ids].mean(0)
        return v / (np.linalg.norm(v) + 1e-12)

    def _request(self, customer_id: str, geohash: str, prefs: Prefs) -> Request:
        return Request(customer_id, geohash, max_price=prefs.max_relative_price,
                       cuisines=prefs.cuisines if (prefs.cuisines and prefs.strict_cuisine) else None,
                       radius_km=prefs.max_distance_km, pref_vector=self.pref_vector(prefs))

    def _item_frame(self, items: np.ndarray, geohash: str) -> pd.DataFrame:
        c = self.cat
        return pd.DataFrame({
            "product_id": c.product_ids[items], "name": c.names[items], "vendor_id": c.vendor_ids[c.item_vendor[items]],
            "cuisine": c.cuisines[c.item_cuisine[items]], "relative_price": c.price[items],
            "distance_km": c.item_distance(geohash)[items], "orders_in_data": self.hist.item_orders[items].astype(int),
        })

    def _nearest_history_names(self, customer_id: str, items: np.ndarray) -> list[str | None]:
        u = self.hist.user_index(customer_id)
        if u < 0:
            return [None] * len(items)
        own = self.hist.user_items_ranked(u)[:50]
        if len(own) == 0:
            return [None] * len(items)
        sims = self.emb[items] @ self.emb[own].T
        best = own[np.argmax(sims, axis=1)]
        return [self.cat.names[b] if b != i else None for b, i in zip(best, items)]

    # ------------------------------------------------------------------ public API
    def recommend(self, customer_id: str, geohash: str, prefs: Prefs | None = None, k: int = 10,
                  exclude: set[str] | None = None) -> tuple[pd.DataFrame, str]:
        prefs = prefs or Prefs()
        req = self._request(customer_id, geohash, prefs)
        strat = self.strategy(customer_id, prefs)
        pool = self.gen.generate([req])[0]
        if len(pool.items) == 0:
            return self._item_frame(np.empty(0, np.int64), geohash), strat
        feat = self.fb.build([req], [pool])
        if uses_ranker(strat):
            feat["score"] = self.ranker.score(feat)
        else:  # popularity order of the pool
            feat["score"] = np.linspace(1.0, 0.0, len(feat), dtype=np.float32)
        feat = feat.sort_values("score", ascending=False, kind="stable")
        if exclude:
            feat = feat[~pd.Series(self.cat.product_ids[feat.item.to_numpy()], index=feat.index).isin(exclude)]
        top = feat.head(k)
        items = top.item.to_numpy()
        out = self._item_frame(items, geohash)
        out["score"] = top.score.to_numpy()
        sim_names = self._nearest_history_names(customer_id, items)
        pc = set(prefs.cuisines)
        rows = top.to_dict("records")
        out["reasons"] = [explain(r, cuisine=c, pref_cuisines=pc, similar_to=s, max_price=prefs.max_relative_price)
                          for r, c, s in zip(rows, out.cuisine, sim_names)]
        smap = dict(zip(pool.items.tolist(), pool.sources.tolist()))
        out["sources"] = [", ".join(n for f, n in [(SRC_HIST, "history"), (SRC_VENDOR, "your restaurants"),
                                                    (SRC_POP, "local popularity"), (SRC_FAISS, "FAISS similarity")]
                                    if smap[int(i)] & f) for i in items]
        out.attrs["strategy_description"] = DESCRIPTIONS[strat]
        out.attrs["pool_size"] = len(pool.items)
        return out.reset_index(drop=True), strat

    def popular_near(self, geohash: str, prefs: Prefs | None = None, k: int = 8) -> pd.DataFrame:
        prefs = prefs or Prefs()
        req = self._request(GUEST_ID, geohash, prefs)
        items = self.hist.popular_items(self.gen.mask_for(req), k, geohash)
        return self._item_frame(items, geohash)

    def new_items(self, customer_id: str, geohash: str, prefs: Prefs | None = None, k: int = 6) -> pd.DataFrame:
        """New-item cold start: feasible items with zero orders in the data, ranked by content similarity
        to the user's history / preference vector, else by their restaurant's popularity."""
        prefs = prefs or Prefs()
        req = self._request(customer_id, geohash, prefs)
        mask = self.gen.mask_for(req) & (self.hist.item_orders == 0)
        cand = np.flatnonzero(mask)
        if len(cand) == 0:
            return self._item_frame(cand, geohash)
        vec, has = self.gen.user_vectors([req])
        if has[0]:
            score = self.emb[cand] @ vec[0]
            basis = "similar to your history/preferences"
        else:
            score = self.hist.vendor_orders[self.cat.item_vendor[cand]]
            basis = "from popular restaurants near you"
        top = cand[np.argsort(-score, kind="stable")[:k]]
        out = self._item_frame(top, geohash)
        out.attrs["basis"] = basis
        return out

    def similar_items(self, product_id: str, geohash: str, k: int = 6) -> pd.DataFrame:
        i = self.cat.pid2idx.get(product_id)
        if i is None:
            return self._item_frame(np.empty(0, np.int64), geohash)
        _, I = faiss_search(self.index, self.emb[i:i + 1], 200)
        mask = self.gen.mask_for(Request(GUEST_ID, geohash))
        row = [int(x) for x in I[0] if x >= 0 and x != i and mask[x]]
        return self._item_frame(np.array(row[:k], dtype=np.int64), geohash)

    def search_by_vector(self, vec: np.ndarray, geohash: str, prefs: Prefs | None = None, k: int = 20) -> pd.DataFrame:
        prefs = prefs or Prefs()
        mask = self.gen.mask_for(self._request(GUEST_ID, geohash, prefs))
        _, I = faiss_search(self.index, vec.reshape(1, -1).astype(np.float32), 600)
        row = [int(x) for x in I[0] if x >= 0 and mask[x]]
        return self._item_frame(np.array(row[:k], dtype=np.int64), geohash)
