"""Ranking metrics with binary relevance, computed per user then averaged over users.

All functions take ``recs``: an ordered list of item ids and ``rel``: a set of relevant item ids.
MRR is truncated at K (reciprocal rank of the first relevant item inside the top K, else 0).
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np


def hits_at_k(recs: Sequence, rel: set, k: int) -> int:
    return sum(1 for r in recs[:k] if r in rel)


def precision_at_k(recs: Sequence, rel: set, k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return hits_at_k(recs, rel, k) / k


def recall_at_k(recs: Sequence, rel: set, k: int) -> float:
    if not rel:
        return float("nan")
    return hits_at_k(recs, rel, k) / len(rel)


def hit_rate_at_k(recs: Sequence, rel: set, k: int) -> float:
    return float(hits_at_k(recs, rel, k) > 0)


def ndcg_at_k(recs: Sequence, rel: set, k: int) -> float:
    if not rel:
        return float("nan")
    dcg = sum(1.0 / np.log2(i + 2) for i, r in enumerate(recs[:k]) if r in rel)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / idcg


def mrr_at_k(recs: Sequence, rel: set, k: int) -> float:
    for i, r in enumerate(recs[:k]):
        if r in rel:
            return 1.0 / (i + 1)
    return 0.0


def candidate_recall(pool: Iterable, rel: set) -> float:
    """Fraction of relevant items that survive candidate retrieval (pool order irrelevant)."""
    if not rel:
        return float("nan")
    pool = set(pool)
    return len(pool & rel) / len(rel)


METRICS: dict[str, Callable] = {
    "precision": precision_at_k,
    "recall": recall_at_k,
    "ndcg": ndcg_at_k,
    "mrr": mrr_at_k,
    "hit_rate": hit_rate_at_k,
}


def per_user_metrics(recs_list: list[Sequence], rels: list[set], ks: Iterable[int]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k in ks:
        for name, fn in METRICS.items():
            out[f"{name}@{k}"] = np.array([fn(r, s, k) for r, s in zip(recs_list, rels)], dtype=float)
    return out


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI, resampling users with replacement. NaNs are dropped."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    step = 50  # chunk resamples to bound memory for ~50k users
    for s in range(0, n_boot, step):
        n = min(step, n_boot - s)
        idx = rng.integers(0, len(v), size=(n, len(v)), dtype=np.int32)
        means[s:s + n] = v[idx].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 42,
                          alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean of (a - b) over the same users with a bootstrap CI. Users with NaN in either are dropped."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    return bootstrap_ci(a[m] - b[m], n_boot, seed, alpha)
