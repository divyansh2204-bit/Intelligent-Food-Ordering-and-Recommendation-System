"""Stage 2 features for (request, candidate item) pairs.

Every value is computed from a ``History`` (interactions with day <= history_end), the
catalogue, the request location and the candidate pool. No target-window data is used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .history import History
from .retrieval import SRC_FAISS, SRC_HIST, SRC_POP, SRC_VENDOR, CandidateGenerator, Pool, Request

NEVER = 999.0  # "days since" value for never

FEATURES = [
    # retrieval signals
    "emb_sim", "has_user_vec", "src_hist", "src_vendor", "src_pop", "src_faiss", "faiss_rank",
    # user-item history
    "ui_count", "ui_days_since", "ui_score",
    # user-vendor history
    "uv_count", "uv_days_since", "uv_score", "uv_share",
    # user profile
    "u_cuisine_share", "u_n_orders", "u_days_since_last", "u_mean_price", "price_diff",
    # item popularity / metadata (point-in-time)
    "i_pop_all", "i_pop_recent", "i_customers", "i_repeat_ratio", "i_share_in_vendor", "i_pop_area", "i_is_new",
    "price",
    # vendor / restaurant metadata
    "v_pop_all", "v_pop_recent", "v_n_items", "v_has_chain", "distance_km", "cuisine",
]
CATEGORICAL = ["cuisine"]
# Features that exist without any user history: used by the cold-start (new-user) ranker.
COLD_FEATURES = ["src_pop", "i_pop_all", "i_pop_recent", "i_customers", "i_repeat_ratio", "i_share_in_vendor",
                 "i_pop_area", "i_is_new", "price", "v_pop_all", "v_pop_recent", "v_n_items", "v_has_chain",
                 "distance_km", "cuisine"]


def _lookup(keys_table: pd.Index, values: dict[str, np.ndarray], query: np.ndarray, default: dict[str, float]):
    idx = keys_table.get_indexer(query)
    hit = idx >= 0
    out = {}
    for name, arr in values.items():
        v = np.full(len(query), default[name], dtype=np.float32)
        v[hit] = arr[idx[hit]]
        out[name] = v
    return out


class FeatureBuilder:
    def __init__(self, gen: CandidateGenerator):
        self.gen = gen
        h: History = gen.hist
        self.h = h
        cat = h.catalog
        self.cat = cat
        n_i, n_v, n_c = cat.n, len(cat.vendor_ids), len(cat.cuisines)
        self.n_i, self.n_v, self.n_c = n_i, n_v, n_c
        ui, uv, uc = h.user_item, h.user_vendor, h.user_cuisine
        self.ui_keys = pd.Index(ui.u.to_numpy(np.int64) * n_i + ui.i.to_numpy(np.int64))
        self.ui_vals = {"ui_count": ui["count"].to_numpy(np.float32),
                        "ui_days_since": (h.history_end - ui.last_day).to_numpy(np.float32),
                        "ui_score": ui.score.to_numpy(np.float32)}
        self.uv_keys = pd.Index(uv.u.to_numpy(np.int64) * n_v + uv.v.to_numpy(np.int64))
        self.uv_vals = {"uv_count": uv["count"].to_numpy(np.float32),
                        "uv_days_since": (h.history_end - uv.last_day).to_numpy(np.float32),
                        "uv_score": uv.score.to_numpy(np.float32)}
        self.uc_keys = pd.Index(uc.u.to_numpy(np.int64) * n_c + uc.c.to_numpy(np.int64))
        self.uc_vals = {"uc_n": uc.n.to_numpy(np.float32)}
        self.v_has_chain = cat.vendors.chain_id.notna().to_numpy(np.float32)

    def build(self, reqs: list[Request], pools: list[Pool]) -> pd.DataFrame:
        h, cat = self.h, self.cat
        lens = np.array([len(p.items) for p in pools])
        row_user = np.repeat(np.arange(len(pools)), lens)
        items = np.concatenate([p.items for p in pools]) if len(pools) else np.empty(0, np.int64)
        src = np.concatenate([p.sources for p in pools]).astype(np.int16) if len(pools) else np.empty(0, np.int16)
        frank = np.concatenate([p.faiss_rank for p in pools]).astype(np.float32) if len(pools) else np.empty(0)
        uidx = np.array([h.user_index(r.customer_id) for r in reqs], dtype=np.int64)
        ru = uidx[row_user]
        vend = cat.item_vendor[items]
        f: dict[str, np.ndarray] = {}

        # embedding similarity (chunked to bound memory)
        U = np.stack([p.user_vec for p in pools]).astype(np.float32) if pools else np.zeros((0, self.gen.emb.shape[1]))
        sim = np.zeros(len(items), dtype=np.float32)
        for s in range(0, len(items), 100_000):
            e = slice(s, s + 100_000)
            sim[e] = np.einsum("ij,ij->i", U[row_user[e]], self.gen.emb[items[e]])
        has_vec = np.array([p.has_vec for p in pools], dtype=np.float32)[row_user]
        f["emb_sim"] = np.where(has_vec > 0, sim, 0).astype(np.float32)
        f["has_user_vec"] = has_vec
        f["src_hist"] = (src & SRC_HIST > 0).astype(np.float32)
        f["src_vendor"] = (src & SRC_VENDOR > 0).astype(np.float32)
        f["src_pop"] = (src & SRC_POP > 0).astype(np.float32)
        f["src_faiss"] = (src & SRC_FAISS > 0).astype(np.float32)
        f["faiss_rank"] = np.where(frank >= 0, frank, NEVER).astype(np.float32)

        known = ru >= 0
        safe_u = np.where(known, ru, 0)
        ui = _lookup(self.ui_keys, self.ui_vals, np.where(known, safe_u * self.n_i + items, -1),
                     {"ui_count": 0, "ui_days_since": NEVER, "ui_score": 0})
        uv = _lookup(self.uv_keys, self.uv_vals, np.where(known, safe_u * self.n_v + vend, -1),
                     {"uv_count": 0, "uv_days_since": NEVER, "uv_score": 0})
        uc = _lookup(self.uc_keys, self.uc_vals, np.where(known, safe_u * self.n_c + cat.item_cuisine[items], -1),
                     {"uc_n": 0})
        f.update(ui)
        f.update(uv)
        n_orders = np.where(known, h.user_n_orders[safe_u], 0).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            f["uv_share"] = np.where(n_orders > 0, uv["uv_count"] / n_orders, 0).astype(np.float32)
            f["u_cuisine_share"] = np.where(n_orders > 0, uc["uc_n"] / n_orders, 0).astype(np.float32)
        f["u_n_orders"] = n_orders
        f["u_days_since_last"] = np.where(known, h.history_end - h.user_last_day[safe_u], NEVER).astype(np.float32)
        f["u_mean_price"] = np.where(known, h.user_mean_price[safe_u], np.nan).astype(np.float32)
        price = cat.price[items]
        f["price_diff"] = np.abs(price - f["u_mean_price"]).astype(np.float32)

        f["i_pop_all"] = np.log1p(h.item_orders[items])
        f["i_pop_recent"] = np.log1p(h.item_orders_recent[items])
        f["i_customers"] = np.log1p(h.item_customers[items])
        f["i_repeat_ratio"] = h.item_repeat_ratio[items]
        f["i_share_in_vendor"] = h.item_share_in_vendor[items]
        area = np.zeros(len(items), dtype=np.float32)
        dist = np.zeros(len(items), dtype=np.float32)
        gh = np.array([r.geohash for r in reqs], dtype=object)[row_user] if len(items) else np.empty(0, object)
        for g in pd.unique(gh):
            m = gh == g
            area[m] = h.area_orders(g)[items[m]]
            dist[m] = cat.vendor_distance(g)[vend[m]]
        f["i_pop_area"] = np.log1p(area)
        f["i_is_new"] = (h.item_orders[items] == 0).astype(np.float32)
        f["price"] = price
        f["v_pop_all"] = np.log1p(h.vendor_orders[vend])
        f["v_pop_recent"] = np.log1p(h.vendor_orders_recent[vend])
        f["v_n_items"] = np.log1p(cat.vendor_n_items[vend]).astype(np.float32)
        f["v_has_chain"] = self.v_has_chain[vend]
        f["distance_km"] = dist
        f["cuisine"] = cat.item_cuisine[items].astype(np.float32)
        df = pd.DataFrame({k: f[k] for k in FEATURES})
        df.insert(0, "item", items)
        df.insert(0, "row_user", row_user)
        return df
