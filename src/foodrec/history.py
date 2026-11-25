"""Catalogue of recommendable items and point-in-time history statistics.

``History`` is always built from interactions with ``day <= history_end`` only. Every
popularity / user feature used by retrieval, baselines and the ranker comes from a
``History`` object, which is how future-data leakage is prevented by construction.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import sparse

from .geo import decode_geohash, haversine_km


class Catalog:
    """Recommendable items (item_kind == 'item'), indexed 0..N-1."""

    def __init__(self, products: pd.DataFrame, vendors: pd.DataFrame):
        items = products[products.is_recommendable].reset_index(drop=True).copy()
        v = vendors.set_index("vendor_id")
        items["primary_cuisine"] = v.loc[items.vendor_id, "primary_cuisine"].values
        self.items = items
        self.vendors = vendors.reset_index(drop=True)
        self.n = len(items)
        self.product_ids = items.product_id.to_numpy()
        self.pid2idx = {p: i for i, p in enumerate(self.product_ids)}
        self.vendor_ids = self.vendors.vendor_id.to_numpy()
        self.vid2idx = {x: i for i, x in enumerate(self.vendor_ids)}
        self.item_vendor = items.vendor_id.map(self.vid2idx).to_numpy()
        self.price = items.unit_price.to_numpy(dtype=np.float32)
        self.cuisines = np.array(sorted(self.vendors.primary_cuisine.unique()))
        self.cuisine2idx = {c: i for i, c in enumerate(self.cuisines)}
        self.vendor_cuisine = self.vendors.primary_cuisine.map(self.cuisine2idx).to_numpy()
        self.item_cuisine = self.vendor_cuisine[self.item_vendor]
        self.vendor_lat = self.vendors.lat.to_numpy()
        self.vendor_lon = self.vendors.lon.to_numpy()
        self.vendor_n_items = np.bincount(self.item_vendor, minlength=len(self.vendors))
        self.available = np.ones(self.n, dtype=bool)
        self.names = items.name.to_numpy()

    def text(self) -> list[str]:
        """Item text for embeddings: product name + vendor cuisine (there are no descriptions)."""
        return [f"{n}. {c}" for n, c in zip(self.items.name, self.items.primary_cuisine)]

    @lru_cache(maxsize=512)
    def vendor_distance(self, geohash: str) -> np.ndarray:
        lat, lon = decode_geohash(geohash)
        return haversine_km(lat, lon, self.vendor_lat, self.vendor_lon).astype(np.float32)

    def item_distance(self, geohash: str) -> np.ndarray:
        return self.vendor_distance(geohash)[self.item_vendor]

    @lru_cache(maxsize=512)
    def _feasible(self, geohash: str, radius_km: float) -> np.ndarray:
        m = (self.vendor_distance(geohash) <= radius_km)[self.item_vendor] & self.available
        m.setflags(write=False)
        return m

    def feasible_mask(self, geohash: str, radius_km: float, max_price: float | None = None,
                      cuisines: tuple[str, ...] | None = None) -> np.ndarray:
        """Explicit constraints only: distance, availability, optional price cap and cuisines."""
        m = self._feasible(geohash, float(radius_km))
        if max_price is not None:
            m = m & (self.price <= max_price)
        if cuisines:
            ids = [self.cuisine2idx[c] for c in cuisines if c in self.cuisine2idx]
            m = m & np.isin(self.item_cuisine, ids)
        return m


class History:
    """Point-in-time statistics from interactions with ``day <= history_end``."""

    def __init__(self, inter: pd.DataFrame, catalog: Catalog, history_end: int, recent_days: int = 14,
                 half_life_days: float = 30.0):
        self.catalog = catalog
        self.history_end = int(history_end)
        h = inter[inter.day <= history_end]
        if len(h) and h.day.max() > history_end:  # defensive, cannot happen
            raise AssertionError("future rows in history")
        self.max_day_seen = int(h.day.max()) if len(h) else -1
        orders = h.drop_duplicates("order_id")
        decay = np.log(2) / half_life_days

        # ---- users
        u = orders.groupby("customer_id").agg(n_orders=("order_id", "size"), last_day=("day", "max"))
        self.user_ids = u.index.to_numpy()
        self.uid2idx = {c: i for i, c in enumerate(self.user_ids)}
        self.user_n_orders = u.n_orders.to_numpy()
        self.user_last_day = u.last_day.to_numpy()
        self.user_last_geohash = orders.sort_values("ts").groupby("customer_id").geohash.last().reindex(self.user_ids).to_numpy()

        # ---- vendor stats (all orders, including non-recommendable lines)
        nv = len(catalog.vendor_ids)
        vidx = orders.vendor_id.map(catalog.vid2idx).to_numpy()
        self.vendor_orders = np.bincount(vidx, minlength=nv).astype(np.float32)
        rec_o = orders.day > history_end - recent_days
        self.vendor_orders_recent = np.bincount(vidx[rec_o.to_numpy()], minlength=nv).astype(np.float32)
        uv = pd.DataFrame({"u": orders.customer_id.map(self.uid2idx).to_numpy(), "v": vidx,
                           "day": orders.day.to_numpy()})
        uv["w"] = np.exp(-decay * (history_end - uv.day))
        self.user_vendor = uv.groupby(["u", "v"]).agg(count=("day", "size"), last_day=("day", "max"),
                                                      score=("w", "sum")).reset_index()
        self.uv_matrix = sparse.csr_matrix((self.user_vendor.score.to_numpy(), (self.user_vendor.u.to_numpy(),
                                            self.user_vendor.v.to_numpy())), shape=(len(self.user_ids), nv))
        uc = uv.assign(c=catalog.vendor_cuisine[uv.v]).groupby(["u", "c"]).size().rename("n").reset_index()
        self.user_cuisine = uc

        # ---- recommendable item interactions
        hi = h[h.product_id.isin(catalog.pid2idx)]
        iidx = hi.product_id.map(catalog.pid2idx).to_numpy()
        uidx = hi.customer_id.map(self.uid2idx).to_numpy()
        n = catalog.n
        self.item_orders = np.bincount(iidx, minlength=n).astype(np.float32)
        rec_i = (hi.day > history_end - recent_days).to_numpy()
        self.item_orders_recent = np.bincount(iidx[rec_i], minlength=n).astype(np.float32)
        ui = pd.DataFrame({"u": uidx, "i": iidx, "day": hi.day.to_numpy()})
        ui["w"] = np.exp(-decay * (history_end - ui.day))
        self.user_item = ui.groupby(["u", "i"]).agg(count=("day", "size"), last_day=("day", "max"),
                                                    score=("w", "sum")).reset_index()
        self.item_customers = np.bincount(self.user_item.i, minlength=n).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            # share of an item's orders that are repeat orders by the same customer
            self.item_repeat_ratio = np.where(self.item_orders > 0,
                                              (self.item_orders - self.item_customers) / self.item_orders, np.nan
                                              ).astype(np.float32)
            vtot = np.bincount(catalog.item_vendor, weights=self.item_orders, minlength=nv)
            self.item_share_in_vendor = np.where(vtot[catalog.item_vendor] > 0,
                                                 self.item_orders / vtot[catalog.item_vendor], 0).astype(np.float32)
        # mean price of the user's recommendable items
        ui_price = ui.assign(p=catalog.price[ui.i])
        mp = ui_price.groupby("u").p.mean()
        self.user_mean_price = np.full(len(self.user_ids), np.nan, dtype=np.float32)
        self.user_mean_price[mp.index.to_numpy()] = mp.to_numpy()
        # area popularity: orders of item by customers located in the same geohash
        ga = hi.assign(i=iidx).groupby(["geohash", "i"]).size().rename("n").reset_index()
        self.area_item = ga
        # sparse user x item score matrix (frequency x recency) for user vectors / re-order lists
        self.ui_matrix = sparse.csr_matrix((self.user_item.score.to_numpy(), (self.user_item.u.to_numpy(),
                                            self.user_item.i.to_numpy())), shape=(len(self.user_ids), n))
        # global popularity: recent orders first, all-time orders as tie-break
        self._pop_score = (self.item_orders_recent + 0.1 * self.item_orders).astype(np.float32)
        self._area_groups = {g: (d.i.to_numpy(), d.n.to_numpy(np.float32)) for g, d in ga.groupby("geohash")}
        self._area_cache: dict[str, np.ndarray] = {}
        self.area_weight_global = 0.05

    # ------------------------------------------------------------------ helpers
    def user_index(self, customer_id: str) -> int:
        return self.uid2idx.get(customer_id, -1)

    def n_orders(self, customer_id: str) -> int:
        i = self.user_index(customer_id)
        return int(self.user_n_orders[i]) if i >= 0 else 0

    def user_items_ranked(self, uidx: int) -> np.ndarray:
        """User's previously ordered items, best first (decayed frequency x recency score)."""
        if uidx < 0:
            return np.empty(0, dtype=np.int64)
        row = self.ui_matrix.getrow(uidx)
        order = np.argsort(-row.data, kind="stable")
        return row.indices[order]

    def user_vendors_ranked(self, uidx: int) -> np.ndarray:
        if uidx < 0:
            return np.empty(0, dtype=np.int64)
        row = self.uv_matrix.getrow(uidx)
        return row.indices[np.argsort(-row.data, kind="stable")]

    def area_score(self, geohash: str | None) -> np.ndarray:
        """Local popularity: orders of each item by customers in ``geohash`` (history window only)
        plus a small global-popularity tie-break. Unknown areas fall back to global popularity."""
        if geohash is None or geohash not in self._area_groups:
            return self._pop_score
        if geohash not in self._area_cache:
            i, n = self._area_groups[geohash]
            s = self.area_weight_global * self._pop_score
            s[i] += n
            self._area_cache[geohash] = s
        return self._area_cache[geohash]

    def area_orders(self, geohash: str | None) -> np.ndarray:
        """Raw count of orders of each item from customers in ``geohash`` (0 if unknown area)."""
        out = np.zeros(self.catalog.n, dtype=np.float32)
        if geohash in self._area_groups:
            i, n = self._area_groups[geohash]
            out[i] = n
        return out

    def popular_items(self, mask: np.ndarray, k: int, geohash: str | None = None) -> np.ndarray:
        """Top-k items by local popularity (see ``area_score``) among those allowed by ``mask``."""
        cand = np.flatnonzero(mask)
        if len(cand) == 0 or k <= 0:
            return cand[:0]
        s = self.area_score(geohash)[cand]
        k = min(k, len(cand))
        # deterministic: score descending, ties broken by catalogue index, independent of k
        kth = np.partition(-s, k - 1)[k - 1]
        sel = np.flatnonzero(-s <= kth)
        order = np.lexsort((cand[sel], -s[sel]))[:k]
        return cand[sel[order]]

    def popular_in_vendor(self, vendor_idx: int, mask: np.ndarray, k: int) -> np.ndarray:
        cand = np.flatnonzero((self.catalog.item_vendor == vendor_idx) & mask)
        s = self._pop_score[cand]
        return cand[np.argsort(-s, kind="stable")[:k]]

    def user_vectors(self, uidx: np.ndarray, emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """L2-normalised weighted mean of the embeddings of each user's past items.

        Returns (vectors, has_vector). Users without recommendable history get a zero vector.
        """
        uidx = np.asarray(uidx)
        out = np.zeros((len(uidx), emb.shape[1]), dtype=np.float32)
        ok = uidx >= 0
        if ok.any():
            m = self.ui_matrix[uidx[ok]]
            vec = np.asarray(m @ emb, dtype=np.float32)
            norm = np.linalg.norm(vec, axis=1, keepdims=True)
            good = norm[:, 0] > 0
            vec[good] /= norm[good]
            out[ok] = vec
            has = np.zeros(len(uidx), dtype=bool)
            has[np.flatnonzero(ok)[good]] = True
            return out, has
        return out, np.zeros(len(uidx), dtype=bool)
