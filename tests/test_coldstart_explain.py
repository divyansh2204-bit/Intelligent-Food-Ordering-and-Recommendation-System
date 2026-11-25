from foodrec import baselines
from foodrec.coldstart import (ESTABLISHED, LIMITED, NEW_POPULARITY, NEW_PREFERENCES, choose_strategy, uses_ranker)
from foodrec.explain import explain
from foodrec.retrieval import Request


def test_choose_strategy():
    assert choose_strategy(0, False) == NEW_POPULARITY and not uses_ranker(NEW_POPULARITY)
    assert choose_strategy(0, True) == NEW_PREFERENCES and uses_ranker(NEW_PREFERENCES)
    assert choose_strategy(1, False) == LIMITED and choose_strategy(2, True) == LIMITED
    assert choose_strategy(3, False) == ESTABLISHED


def test_baselines_on_toy(toy):
    g = toy["gen"]
    pid = toy["cat"].product_ids
    r_c1 = baselines.reorder(g, [Request("c1", "u6sce")], 3)[0]
    assert [pid[i] for i in r_c1][:1] == ["p1"]
    new = [Request("c3", "u6sce")]
    pop = baselines.popularity(g, new, 4)
    assert baselines.reorder(g, new, 4) == pop and baselines.content(g, new, 4) == pop
    for recs in (pop[0], r_c1):
        assert not {pid[i] for i in recs} & {"p8", "p9"}


def test_explanations_never_invent_history():
    row = {"u_n_orders": 0, "ui_count": 3, "uv_count": 2, "u_cuisine_share": 0.9, "emb_sim": 0.9,
           "i_pop_area": 1.0, "src_pop": 1, "distance_km": 3.2}
    rs = explain(row, cuisine="thai", similar_to="Pad Thai")
    assert not any("ordered" in r or "often" in r or "Similar" in r for r in rs)
    assert "Popular with customers in your area" in rs and rs[-1] == "About 3.2 km away"


def test_explanations_grounded_in_features():
    row = {"u_n_orders": 4, "ui_count": 2, "uv_count": 3, "u_cuisine_share": 0.5, "emb_sim": 0.2,
           "i_pop_area": 0, "src_pop": 0, "distance_km": 0.0, "price": 0.3}
    rs = explain(row, cuisine="thai", pref_cuisines={"thai"}, max_price=0.5)
    assert rs[0] == "You ordered this 2 times before"
    assert "Matches your selected cuisine preference (thai)" in rs
    assert rs[-1] == "In your delivery area"
    row2 = dict(row, ui_count=0, emb_sim=0.8)
    assert any(r.startswith("From a restaurant you ordered from 3 times") for r in explain(row2, cuisine="x"))
    assert any(r.startswith("Similar to items") for r in explain(row2, cuisine="x", similar_to="Pad Thai"))
