"""Short, feature-grounded explanations for a recommended item.

Each reason is emitted only when the corresponding feature value supports it; history-based
reasons require the user to actually have history (u_n_orders > 0).
"""
from __future__ import annotations


def explain(row: dict, *, cuisine: str, pref_cuisines: set[str] | None = None, similar_to: str | None = None,
            max_price: float | None = None, max_reasons: int = 3) -> list[str]:
    reasons: list[str] = []
    has_history = row.get("u_n_orders", 0) > 0
    pref_cuisines = pref_cuisines or set()
    if has_history and row.get("ui_count", 0) > 0:
        n = int(row["ui_count"])
        reasons.append(f"You ordered this {n} time{'s' if n != 1 else ''} before")
    elif has_history and row.get("uv_count", 0) > 0:
        n = int(row["uv_count"])
        reasons.append(f"From a restaurant you ordered from {n} time{'s' if n != 1 else ''}")
    if cuisine in pref_cuisines:
        reasons.append(f"Matches your selected cuisine preference ({cuisine})")
    if has_history and similar_to and row.get("ui_count", 0) == 0 and row.get("emb_sim", 0) > 0.5:
        reasons.append(f"Similar to items you previously ordered (e.g. “{similar_to}”)")
    if has_history and row.get("ui_count", 0) == 0 and row.get("u_cuisine_share", 0) >= 0.25 and cuisine not in pref_cuisines:
        reasons.append(f"You often order {cuisine} ({row['u_cuisine_share']:.0%} of your orders)")
    if row.get("i_pop_area", 0) > 0 and (row.get("src_pop", 0) > 0 or not has_history):
        reasons.append("Popular with customers in your area")
    if row.get("i_is_new", 0) > 0:
        reasons.append("New on the menu (no orders in the data yet)")
    if max_price is not None and row.get("price", 1) <= max_price:
        reasons.append("Within your relative-price limit")
    reasons = reasons[:max_reasons]
    d = row.get("distance_km")
    if d is not None:
        reasons.append("In your delivery area" if d < 0.5 else f"About {d:.1f} km away")
    return reasons
