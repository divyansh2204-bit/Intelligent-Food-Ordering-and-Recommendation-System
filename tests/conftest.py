"""Test fixtures.

The TOY fixture below is a hand-sized, DHRD-shaped dataset that exists only to unit-test code paths
with known answers. It is never used for training or evaluation. Integration tests use the real
processed DHRD data and skip when it is not present.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from foodrec.config import load_config
from foodrec.data import build_interactions, build_products, build_vendors, processed_available
from foodrec.history import Catalog, History
from foodrec.retrieval import CandidateGenerator, build_index

TRAIN_END = 10


def _raw():
    vendors = pd.DataFrame({
        "vendor_id": ["v1", "v2", "v3"], "chain_id": ["c1", np.nan, np.nan],
        "geohash": ["u6sce", "u6scd", "u7xqm"],  # v3 is ~700 km away from Stockholm
        "primary_cuisine": ["pizza", "thai", "sushi"],
    })
    products = pd.DataFrame({
        "vendor_id": ["v1", "v1", "v1", "v1", "v2", "v2", "v2", "v3", "v3", "v2", "v1"],
        "product_id": [f"p{i}" for i in range(1, 12)],
        "name": ["Margherita", "Capricciosa", "Small", "Ost", "Pad Thai", "Green Curry", "Spring Roll",
                 "Salmon Nigiri", "Maki Mix", "Tom Yum", "Extra ost"],
        "unit_price": [0.40, 0.45, 0.10, 0.0, 0.50, 0.55, 0.20, 0.70, 0.60, 0.50, 0.05],
    })
    rows = [  # customer, geohash, order_id, vendor, product, day, time
        ("c1", "u6sce", 0, "v1", "p1", 1, "12:00:00"), ("c1", "u6sce", 0, "v1", "p1", 1, "12:00:00"),
        ("c1", "u6sce", 0, "v1", "p3", 1, "12:00:00"),
        ("c1", "u6sce", 1, "v1", "p1", 5, "18:30:00"), ("c1", "u6sce", 1, "v1", "p2", 5, "18:30:00"),
        ("c1", "u6sce", 2, "v2", "p5", 9, "19:00:00"),
        ("c2", "u6sce", 3, "v2", "p5", 2, "11:00:00"), ("c2", "u6sce", 3, "v2", "p7", 2, "11:00:00"),
        ("c4", "u6scd", 4, "v2", "p5", 3, "20:00:00"), ("c4", "u6scd", 5, "v2", "p6", 6, "20:15:00"),
        # test period (days 11-14)
        ("c1", "u6sce", 6, "v1", "p1", 12, "12:10:00"),
        ("c2", "u6sce", 7, "v2", "p6", 11, "13:00:00"),
        ("c3", "u6sce", 8, "v1", "p1", 13, "17:00:00"),
    ]
    o = pd.DataFrame(rows, columns=["customer_id", "geohash", "order_id", "vendor_id", "product_id", "day", "order_time"])
    o["day_of_week"] = (o.day + 6) % 7
    o["order_day"] = o.day.astype(str) + " days"
    o = o.drop(columns="day")[["customer_id", "geohash", "order_id", "vendor_id", "product_id", "day_of_week",
                               "order_time", "order_day"]]
    days = o.order_day.str.split().str[0].astype(int)
    return {"orders": o, "orders_train": o[days <= TRAIN_END], "orders_test": o[days > TRAIN_END],
            "products": products, "vendors": vendors}


@pytest.fixture
def toy_raw():
    return _raw()


@pytest.fixture
def toy():
    raw = _raw()
    inter = build_interactions(raw)
    products = build_products(raw)
    vendors = build_vendors(raw)
    cat = Catalog(products, vendors)
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(cat.n, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    hist = History(inter, cat, TRAIN_END, recent_days=5, half_life_days=30)
    cfg = copy.deepcopy(load_config().raw)
    cfg["retrieval"].update(pool_size=5, history_cap=3, vendor_cap=2, vendor_items_per_vendor=2, popular_cap=2,
                            faiss_search_k=10, faiss_cap=2, faiss_neighbourhood=10, feasibility_km=8.0)
    gen = CandidateGenerator(cat, hist, emb, build_index(emb, "flat"), cfg)
    return {"raw": raw, "inter": inter, "products": products, "vendors": vendors, "cat": cat, "emb": emb,
            "hist": hist, "gen": gen, "cfg": cfg}


requires_data = pytest.mark.skipif(not processed_available(), reason="processed DHRD data not built")


def artifacts_available() -> bool:
    cfg = load_config()
    return (processed_available() and (cfg.path("models_dir") / "ranker.joblib").exists()
            and (cfg.path("models_dir") / "serving" / "catalog_history.joblib").exists())


requires_artifacts = pytest.mark.skipif(not artifacts_available(), reason="trained artifacts not built")
