"""Baseline recommenders. All respect the same explicit constraints (feasibility mask) as the two-stage system."""
from __future__ import annotations

import numpy as np

from .retrieval import CandidateGenerator, Request


def _fill(primary: list[int], fallback, k: int) -> list[int]:
    seen = set(primary)
    out = list(primary[:k])
    for it in fallback:
        if len(out) >= k:
            break
        it = int(it)
        if it not in seen:
            out.append(it)
            seen.add(it)
    return out


def popularity(gen: CandidateGenerator, reqs: list[Request], k: int) -> list[list[int]]:
    """Local popularity: most ordered feasible items among customers in the request geohash."""
    return [list(map(int, gen.hist.popular_items(gen.mask_for(r), k, r.geohash))) for r in reqs]


def content(gen: CandidateGenerator, reqs: list[Request], k: int) -> list[list[int]]:
    """FAISS nearest neighbours of the user's embedding vector; popularity fallback for users without one."""
    res = gen.faiss_only(reqs, k)
    out = []
    for r, items in zip(reqs, res):
        primary = list(map(int, items))
        if len(primary) < k:
            primary = _fill(primary, gen.hist.popular_items(gen.mask_for(r), 2 * k, r.geohash), k)
        out.append(primary)
    return out


def reorder(gen: CandidateGenerator, reqs: list[Request], k: int) -> list[list[int]]:
    """The user's own previously ordered items by frequency x recency, then popular items from the
    vendors they ordered from, then local popularity (for users with little or no history)."""
    h = gen.hist
    out = []
    for r in reqs:
        mask = gen.mask_for(r)
        u = h.user_index(r.customer_id)
        own = [int(i) for i in h.user_items_ranked(u) if mask[i]]
        recs = own[:k]
        if len(recs) < k:
            for v in h.user_vendors_ranked(u):
                recs = _fill(recs, h.popular_in_vendor(int(v), mask, k), k)
                if len(recs) >= k:
                    break
        if len(recs) < k:
            recs = _fill(recs, h.popular_items(mask, 2 * k, r.geohash), k)
        out.append(recs)
    return out
