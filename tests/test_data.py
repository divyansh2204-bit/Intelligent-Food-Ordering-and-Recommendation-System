import pandas as pd

from foodrec.data import classify_item, parse_day, parse_seconds, validate


def test_classify_item_rules():
    assert classify_item("Margherita", 0.4) == "item"
    assert classify_item("Ost", 0.0) == "zero_price_addon"
    for g in ["Small", "standard", "Stor", "Liten", "12 bitar", "30 cm", "Dubbel"]:
        assert classify_item(g, 0.3) == "generic_option", g
    assert classify_item("Extra ost", 0.05) == "modifier"
    assert classify_item("Utan lök", 0.01) == "modifier"
    # words that merely start like a modifier/size are not flagged
    assert classify_item("Medaljong med pommes och bearnaise", 0.5) == "item"
    assert classify_item("Stor Kebabtallrik", 0.5) == "item"


def test_parse_relative_day_and_time():
    assert parse_day(pd.Series(["11 days", "0 days", "1 day"])).tolist() == [11, 0, 1]
    assert parse_seconds(pd.Series(["16:00:16"])).tolist() == [57616]


def test_interactions_quantity_and_split(toy):
    inter = toy["inter"]
    row = inter[(inter.order_id == 0) & (inter.product_id == "p1")]
    assert row.quantity.iat[0] == 2  # duplicate rows encode quantity
    assert set(inter.split) == {"train", "test"}
    assert inter.loc[inter.split == "train", "day"].max() < inter.loc[inter.split == "test", "day"].min()
    assert inter.ts.is_monotonic_increasing


def test_products_recommendable_flag(toy):
    p = toy["products"].set_index("product_id")
    assert not p.loc["p3", "is_recommendable"] and not p.loc["p4", "is_recommendable"]
    assert not p.loc["p11", "is_recommendable"] and p.loc["p1", "is_recommendable"]


def test_validation_passes_and_detects_broken_split(toy):
    r = validate(toy["raw"], toy["inter"], toy["products"], toy["vendors"], 10)
    assert r.ok, r.to_markdown()
    r2 = validate(toy["raw"], toy["inter"], toy["products"], toy["vendors"], 11)  # wrong cut -> fails
    assert not r2.ok
