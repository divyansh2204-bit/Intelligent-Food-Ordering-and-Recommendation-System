import numpy as np

from foodrec.retrieval import SRC_HIST, SRC_POP, Request, build_index, faiss_search


def ids(toy, items):
    return {toy["cat"].product_ids[i] for i in items}


def test_faiss_index_exact_self_match(toy):
    emb = toy["emb"]
    for kind in ["flat"]:
        idx = build_index(emb, kind)
        D, I = faiss_search(idx, emb, 3)
        assert (I[:, 0] == np.arange(len(emb))).all()
        assert np.allclose(D[:, 0], 1.0, atol=1e-5)


def test_pool_respects_feasibility_and_size(toy):
    pool = toy["gen"].generate([Request("c1", "u6sce")])[0]
    got = ids(toy, pool.items)
    assert len(pool.items) <= 5 and len(set(pool.items)) == len(pool.items)
    assert not got & {"p8", "p9"}            # sushi vendor is ~700 km away
    assert toy["cat"].product_ids[pool.items[0]] == "p1"   # most frequent past item first
    assert pool.sources[0] & SRC_HIST


def test_explicit_constraints(toy):
    g = toy["gen"]
    assert ids(toy, g.generate([Request("c1", "u6sce", max_price=0.42)])[0].items) <= {"p1", "p7"}
    assert ids(toy, g.generate([Request("c1", "u6sce", cuisines=("thai",))])[0].items) <= {"p5", "p6", "p7", "p10"}
    assert ids(toy, g.generate([Request("c1", "u6sce", radius_km=0.5)])[0].items) <= {"p1", "p2"}


def test_availability_filter(toy):
    cat = toy["cat"]
    cat.available[cat.pid2idx["p1"]] = False
    cat._feasible.cache_clear()
    try:
        assert "p1" not in ids(toy, toy["gen"].generate([Request("c1", "u6sce")])[0].items)
    finally:
        cat.available[:] = True
        cat._feasible.cache_clear()


def test_new_user_gets_popularity_pool(toy):
    pool = toy["gen"].generate([Request("c3", "u6sce")])[0]
    assert not pool.has_vec
    assert (pool.sources == SRC_POP).all()
    pop = toy["hist"].popular_items(toy["gen"].mask_for(Request("c3", "u6sce")), 5, "u6sce")
    assert list(pool.items) == list(pop)


def test_pref_vector_enables_faiss_for_new_user(toy):
    v = toy["emb"][toy["cat"].pid2idx["p6"]]
    pool = toy["gen"].generate([Request("c3", "u6sce", pref_vector=v)])[0]
    assert pool.has_vec


def test_popularity_order_is_prefix_consistent(toy):
    m = toy["gen"].mask_for(Request("c3", "u6sce"))
    h = toy["hist"]
    full = list(h.popular_items(m, 6, "u6sce"))
    for k in range(1, 6):
        assert list(h.popular_items(m, k, "u6sce")) == full[:k]
