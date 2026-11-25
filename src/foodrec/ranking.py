"""Stage 2 ranking model (scikit-learn) and training-data construction.

Label: 1 if the candidate item is in the user's target set (ordered during the target window), else 0.
Negative sampling: negatives are drawn uniformly from the same user's retrieval pool (hard negatives,
so training matches serving: the ranker only ever sees retrieved candidates). Users whose pool holds
no positive are dropped from training. Unordered does not mean disliked (implicit feedback).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import CATEGORICAL, FEATURES


def label_rows(feat: pd.DataFrame, targets: list[set]) -> np.ndarray:
    ru = feat.row_user.to_numpy()
    it = feat.item.to_numpy()
    return np.fromiter((it[j] in targets[ru[j]] for j in range(len(feat))), dtype=np.int8, count=len(feat))


def sample_negatives(feat: pd.DataFrame, y: np.ndarray, neg_per_pos: int, rng: np.random.Generator,
                     min_neg: int = 10) -> np.ndarray:
    """Return row indices: all positives + up to max(min_neg, neg_per_pos * n_pos) random pool negatives
    per user, for users with at least one positive in their pool."""
    ru = feat.row_user.to_numpy()
    keep = []
    order = np.argsort(ru, kind="stable")
    bounds = np.flatnonzero(np.diff(ru[order])) + 1
    for grp in np.split(order, bounds):
        pos = grp[y[grp] == 1]
        if len(pos) == 0:
            continue
        neg = grp[y[grp] == 0]
        n = min(len(neg), max(min_neg, neg_per_pos * len(pos)))
        keep.append(pos)
        keep.append(rng.choice(neg, size=n, replace=False))
    return np.sort(np.concatenate(keep)) if keep else np.empty(0, dtype=np.int64)


@dataclass
class Ranker:
    kind: str = "hgb"
    params: dict = field(default_factory=dict)
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    model: object = None
    meta: dict = field(default_factory=dict)

    def _make(self):
        if self.kind == "hgb":
            cat_mask = [f in CATEGORICAL for f in self.features]
            return HistGradientBoostingClassifier(categorical_features=cat_mask, random_state=self.params.get("seed", 42),
                                                  **{k: v for k, v in self.params.items() if k != "seed"})
        if self.kind == "logreg":
            return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(max_iter=2000, C=1.0))
        raise ValueError(self.kind)

    def __post_init__(self):
        if self.kind == "logreg":  # a linear model cannot use an integer-coded category meaningfully
            self.features = [f for f in self.features if f not in CATEGORICAL]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Ranker":
        self.model = self._make()
        self.model.fit(X[self.features], y)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.features])[:, 1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"kind": self.kind, "params": self.params, "features": self.features, "model": self.model,
                     "meta": self.meta}, path)

    @classmethod
    def load(cls, path: Path) -> "Ranker":
        d = joblib.load(path)
        return cls(kind=d["kind"], params=d["params"], features=d["features"], model=d["model"], meta=d["meta"])


def top_k_per_user(feat: pd.DataFrame, scores: np.ndarray, n_users: int, k: int) -> list[list[int]]:
    """Sort each user's candidates by descending score (stable on pool order) and keep k."""
    ru = feat.row_user.to_numpy()
    it = feat.item.to_numpy()
    order = np.lexsort((np.arange(len(scores)), -scores, ru))
    out: list[list[int]] = [[] for _ in range(n_users)]
    for j in order:
        lst = out[ru[j]]
        if len(lst) < k:
            lst.append(int(it[j]))
    return out
