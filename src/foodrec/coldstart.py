"""Recommendation strategy per user segment / item situation.

| situation                         | strategy                                                                 |
|-----------------------------------|--------------------------------------------------------------------------|
| new user, no explicit preferences | local popularity (pool = popular feasible items, kept in popularity order) |
| new user with explicit preferences| FAISS retrieval from a preference vector + cuisine/price filters, ranked  |
| limited history (1-2 orders)      | full candidate pool (history, vendors, popularity, FAISS) + learned ranker |
| established (3+ orders)           | same two-stage pipeline; history features dominate                       |
| new menu items (no orders yet)    | reachable only through content (FAISS) retrieval; surfaced in a dedicated |
|                                   | "new on the menu" list ranked by embedding similarity / cuisine preference|

Why new users skip the ranker: on the validation window the learned ranker did not beat plain local
popularity for users without history (NDCG@10 0.0327 vs 0.0346), because every user-history feature is
empty for them. See evaluation/ranker_validation.json ("new_user_strategy").
"""
from __future__ import annotations

NEW_POPULARITY = "new_user_popularity"
NEW_PREFERENCES = "new_user_preferences"
LIMITED = "limited_history"
ESTABLISHED = "established_history"

DESCRIPTIONS = {
    NEW_POPULARITY: "New user: popular dishes near you (no history yet).",
    NEW_PREFERENCES: "New user: dishes matching your selected preferences, ranked by the model.",
    LIMITED: "Limited history: your few past orders blended with nearby popular dishes, ranked by the model.",
    ESTABLISHED: "Established history: candidates from your orders, your restaurants, similar dishes and local favourites, ranked by the model.",
}


def choose_strategy(n_orders: int, has_preferences: bool, limited_max: int = 2) -> str:
    if n_orders <= 0:
        return NEW_PREFERENCES if has_preferences else NEW_POPULARITY
    if n_orders <= limited_max:
        return LIMITED
    return ESTABLISHED


def uses_ranker(strategy: str) -> bool:
    return strategy != NEW_POPULARITY
