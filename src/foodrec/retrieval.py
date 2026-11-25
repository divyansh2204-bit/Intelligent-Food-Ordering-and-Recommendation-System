"""Stage 1: candidate retrieval.

The candidate pool for a request is the union of three sources, in this order, all restricted
by explicit constraints (delivery feasibility radius, availability, optional price / cuisine):

1. ``hist``  - the user's previously ordered items (re-order candidates), capped.
2. ``vendor`` - popular items from vendors the user ordered from before, capped.
3. ``pop``   - local popularity (orders by customers in the same geohash), capped.
4. ``faiss`` - nearest items to the user's embedding vector in a FAISS inner-product index.

The pool is filled up to ``pool_size``. New users (no vector, no history) get a popularity pool,
or a FAISS pool seeded by an explicit-preference vector when one is supplied (app only).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import faiss
import numpy as np

from .history import Catalog, History

SRC_HIST, SRC_POP, SRC_FAISS, SRC_VENDOR = 1, 2, 4, 8


# --------------------------------------------------------------------------------------
# FAISS index
# --------------------------------------------------------------------------------------
def build_index(emb: np.ndarray, index_type: str = "flat", nlist: int = 256, nprobe: int = 16) -> faiss.Index:
    emb = np.ascontiguousarray(emb, dtype=np.float32)
    d = emb.shape[1]
    if index_type == "flat":
        index = faiss.IndexFlatIP(d)
    elif index_type == "ivf":
        quant = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(emb)
        index.nprobe = nprobe
    else:
        raise ValueError(index_type)
    index.add(emb)
    return index


def save_index(index: faiss.Index, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_index(path: Path) -> faiss.Index:
    return faiss.read_index(str(path))


def faiss_search(index: faiss.Index, vecs: np.ndarray, k: int, batch: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    vecs = np.ascontiguousarray(vecs, dtype=np.float32)
    D = np.empty((len(vecs), k), dtype=np.float32)
    I = np.empty((len(vecs), k), dtype=np.int64)
    for s in range(0, len(vecs), batch):
        D[s:s + batch], I[s:s + batch] = index.search(vecs[s:s + batch], k)
    return D, I


# --------------------------------------------------------------------------------------
# Requests and pools
# --------------------------------------------------------------------------------------
@dataclass
class Request:
    customer_id: str
    geohash: str
    max_price: float | None = None
    cuisines: tuple[str, ...] | None = None
    radius_km: float | None = None
    pref_vector: np.ndarray | None = None  # explicit-preference vector (app only)


@dataclass
class Pool:
    items: np.ndarray                 # catalogue indices
    sources: np.ndarray               # bitmask of SRC_* per item
    faiss_rank: np.ndarray            # rank among FAISS results (or -1)
    user_vec: np.ndarray | None = None
    has_vec: bool = False
    meta: dict = field(default_factory=dict)


class CandidateGenerator:
    def __init__(self, catalog: Catalog, history: History, emb: np.ndarray, index: faiss.Index, cfg: dict):
        self.cat, self.hist, self.emb, self.index = catalog, history, emb, index
        r = cfg["retrieval"]
        self.radius = float(r["feasibility_km"])
        self.pool_size = int(r["pool_size"])
        self.history_cap = int(r["history_cap"])
        self.popular_cap = int(r["popular_cap"])
        self.search_k = int(r["faiss_search_k"])
        self.vendor_cap = int(r.get("vendor_cap", 0))
        self.faiss_cap = int(r.get("faiss_cap", self.pool_size))
        self.faiss_order = r.get("faiss_order", "similarity")
        self.faiss_neighbourhood = int(r.get("faiss_neighbourhood", self.search_k))
        self.vendor_items_per_vendor = int(r.get("vendor_items_per_vendor", 10))

    def mask_for(self, req: Request) -> np.ndarray:
        return self.cat.feasible_mask(req.geohash, req.radius_km or self.radius, req.max_price, req.cuisines)

    def user_vectors(self, reqs: list[Request]) -> tuple[np.ndarray, np.ndarray]:
        uidx = np.array([self.hist.user_index(r.customer_id) for r in reqs])
        vecs, has = self.hist.user_vectors(uidx, self.emb)
        for j, r in enumerate(reqs):
            if r.pref_vector is not None:
                pv = r.pref_vector / (np.linalg.norm(r.pref_vector) + 1e-12)
                vecs[j] = pv if not has[j] else (vecs[j] + 0.5 * pv) / np.linalg.norm(vecs[j] + 0.5 * pv)
                has[j] = True
        return vecs, has

    def generate(self, reqs: list[Request], sources: tuple[str, ...] = ("hist", "vendor", "pop", "faiss"),
                 pool_size: int | None = None) -> list[Pool]:
        size = pool_size or self.pool_size
        vecs, has = self.user_vectors(reqs)
        faiss_I = None
        if "faiss" in sources and has.any():
            _, I = faiss_search(self.index, vecs[has], self.search_k)
            faiss_I = np.full((len(reqs), self.search_k), -1, dtype=np.int64)
            faiss_I[has] = I
        pools = []
        for j, req in enumerate(reqs):
            mask = self.mask_for(req)
            uidx = self.hist.user_index(req.customer_id)
            items: list[int] = []
            src: dict[int, int] = {}
            frank: dict[int, int] = {}

            def add(seq, flag, cap):
                n = 0
                for it in seq:
                    it = int(it)
                    if n >= cap or len(items) >= size:
                        break
                    if it < 0 or not mask[it]:
                        continue
                    if it in src:
                        src[it] |= flag
                        continue
                    src[it] = flag
                    items.append(it)
                    n += 1

            if "hist" in sources and uidx >= 0:
                add(self.hist.user_items_ranked(uidx), SRC_HIST, self.history_cap)
            n_hist = len(items)
            has_hist = n_hist > 0
            if "vendor" in sources and uidx >= 0 and self.vendor_cap > 0:
                start = len(items)
                for v in self.hist.user_vendors_ranked(uidx):
                    if len(items) - start >= self.vendor_cap:
                        break
                    add(self.hist.popular_in_vendor(int(v), mask, self.vendor_items_per_vendor + n_hist),
                        SRC_VENDOR, min(self.vendor_items_per_vendor, self.vendor_cap - (len(items) - start)))
            if "pop" in sources:
                cap = self.popular_cap if (has[j] or has_hist) else size
                add(self.hist.popular_items(mask, cap + n_hist, req.geohash), SRC_POP, cap)
            if faiss_I is not None and has[j]:
                row = faiss_I[j]
                for r_, it in enumerate(row):
                    if it >= 0:
                        frank.setdefault(int(it), r_)
                # mark FAISS hits already in the pool, then fill
                for it in list(src):
                    if it in frank:
                        src[it] |= SRC_FAISS
                if self.faiss_order == "popularity":
                    # keep the semantic neighbourhood (top faiss_neighbourhood by similarity), order it by local popularity
                    nb = row[:self.faiss_neighbourhood]
                    nb = nb[nb >= 0]
                    sc = self.hist.area_score(req.geohash)[nb]
                    row = nb[np.argsort(-sc, kind="stable")]
                add(row, SRC_FAISS, self.faiss_cap)
            if len(items) < size and "pop" in sources:  # top up (e.g. tiny feasible set)
                add(self.hist.popular_items(mask, size * 2, req.geohash), SRC_POP, size)
            it_arr = np.array(items, dtype=np.int64)
            pools.append(Pool(items=it_arr, sources=np.array([src[i] for i in items], dtype=np.int8),
                              faiss_rank=np.array([frank.get(i, -1) for i in items], dtype=np.int32),
                              user_vec=vecs[j], has_vec=bool(has[j]),
                              meta={"n_hist": n_hist, "feasible": int(mask.sum())}))
        return pools

    def faiss_only(self, reqs: list[Request], k: int) -> list[np.ndarray]:
        """Pure content retrieval: top-k feasible FAISS neighbours of the user vector."""
        vecs, has = self.user_vectors(reqs)
        out = [np.empty(0, dtype=np.int64)] * len(reqs)
        if not has.any():
            return out
        _, I = faiss_search(self.index, vecs[has], self.search_k)
        for row, j in zip(I, np.flatnonzero(has)):
            mask = self.mask_for(reqs[j])
            row = row[row >= 0]
            out[j] = row[mask[row]][:k]
        return out
