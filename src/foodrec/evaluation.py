"""Evaluation protocol: build held-out requests/targets for a time window and score systems on them."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Window
from .history import Catalog, History
from .metrics import bootstrap_ci, candidate_recall, per_user_metrics, recall_at_k
from .retrieval import Request

SEGMENTS = ("new", "limited", "established")


def segment_of(n_orders: int, seg_cfg: dict) -> str:
    for name in SEGMENTS:
        lo, hi = seg_cfg[name]
        if lo <= n_orders <= hi:
            return name
    raise ValueError(n_orders)


@dataclass
class EvalSet:
    window: Window
    users: pd.DataFrame          # customer_id, geohash, segment, n_orders
    targets: list[set]           # catalogue indices relevant for each user
    repeat_targets: list[set]    # targets the user already ordered in history
    new_targets: list[set]       # targets new to the user
    new_item_targets: list[set]  # targets with zero orders in history (item cold start)

    @property
    def requests(self) -> list[Request]:
        return [Request(c, g) for c, g in zip(self.users.customer_id, self.users.geohash)]

    def __len__(self):
        return len(self.users)


def build_eval_set(inter: pd.DataFrame, catalog: Catalog, history: History, window: Window, seg_cfg: dict,
                   max_users: int | None = None, seed: int = 42) -> EvalSet:
    """Relevant items = distinct recommendable products a customer ordered in the target window.

    The request location is the geohash of the customer's first order in the target window
    (the location the app would know at request time). Customers with no recommendable target are skipped.
    """
    if history.history_end >= window.target_start:
        raise AssertionError("history overlaps the target window")
    t = inter[(inter.day >= window.target_start) & (inter.day <= window.target_end)]
    t = t[t.product_id.isin(catalog.pid2idx)]
    first = t.sort_values("ts").groupby("customer_id").geohash.first()
    tg = t.assign(i=t.product_id.map(catalog.pid2idx)).groupby("customer_id").i.agg(lambda s: set(map(int, s)))
    users = pd.DataFrame({"customer_id": tg.index, "geohash": first.reindex(tg.index).values})
    if max_users and len(users) > max_users:
        users = users.sample(max_users, random_state=seed)
    users = users.sort_values("customer_id").reset_index(drop=True)
    users["n_orders"] = [history.n_orders(c) for c in users.customer_id]
    users["segment"] = [segment_of(n, seg_cfg) for n in users.n_orders]
    targets = [tg[c] for c in users.customer_id]
    rep, new, newi = [], [], []
    for c, s in zip(users.customer_id, targets):
        u = history.user_index(c)
        own = set(map(int, history.user_items_ranked(u))) if u >= 0 else set()
        rep.append(s & own)
        new.append(s - own)
        newi.append({i for i in s if history.item_orders[i] == 0})
    return EvalSet(window, users, targets, rep, new, newi)


def score_system(es: EvalSet, recs: list[list[int]], ks, pools: list | None = None) -> dict[str, np.ndarray]:
    m = per_user_metrics(recs, es.targets, ks)
    for k in ks:
        m[f"recall_repeat@{k}"] = np.array([recall_at_k(r, s, k) for r, s in zip(recs, es.repeat_targets)])
        m[f"recall_newtouser@{k}"] = np.array([recall_at_k(r, s, k) for r, s in zip(recs, es.new_targets)])
    if pools is not None:
        m["candidate_recall"] = np.array([candidate_recall(p, s) for p, s in zip(pools, es.targets)])
        m["candidate_recall_repeat"] = np.array([candidate_recall(p, s) for p, s in zip(pools, es.repeat_targets)])
        m["candidate_recall_newtouser"] = np.array([candidate_recall(p, s) for p, s in zip(pools, es.new_targets)])
        m["candidate_recall_newitem"] = np.array([candidate_recall(p, s) for p, s in zip(pools, es.new_item_targets)])
    return m


def summarise(es: EvalSet, results: dict[str, dict[str, np.ndarray]], metrics: list[str], n_boot: int,
              seed: int) -> pd.DataFrame:
    """Long table: system x segment x metric with mean, 95% bootstrap CI and the number of users."""
    rows = []
    segs = {"all": np.ones(len(es), bool)} | {s: (es.users.segment == s).to_numpy() for s in SEGMENTS}
    for sysname, m in results.items():
        for seg, mask in segs.items():
            for met in metrics:
                if met not in m:
                    continue
                v = m[met][mask]
                n = int((~np.isnan(v)).sum())
                mean, lo, hi = bootstrap_ci(v, n_boot, seed)
                rows.append({"system": sysname, "segment": seg, "metric": met, "mean": mean, "ci_low": lo,
                             "ci_high": hi, "n_users": n})
    return pd.DataFrame(rows)
