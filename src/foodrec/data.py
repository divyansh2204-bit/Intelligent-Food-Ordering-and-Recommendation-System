"""Raw DHRD ingestion, catalogue classification, validation and processed-data IO.

Everything here works from the real Delivery Hero files. Nothing is synthesised.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, load_config
from .geo import decode_geohash

# --------------------------------------------------------------------------------------
# Catalogue classification
# --------------------------------------------------------------------------------------
# Generic option names: sizes / variants that are only meaningful as a choice inside another
# product (e.g. "Small", "Standard", "Stor"). Swedish + English, matched on the whole name.
_SIZE_WORDS = (
    "small|medium|large|regular|standard|normal|mini|maxi|xs|s|m|l|xl|xxl|"
    "liten|litet|mellan|stor|stort|halv|hel|single|double|dubbel|enkel|"
    "familj|family|junior|barn|vuxen|kids|default|basic|bas"
)
_GENERIC_RE = re.compile(
    rf"^(?:{_SIZE_WORDS})(?:\s+(?:storlek|size|pizza|portion|meny|menu))?$"
    r"|^\d+([.,]\d+)?\s?(?:cm|cl|ml|dl|l|st|bitar|pcs|g|gram)$"
)
# Modifiers: short "extra X" / "utan X" ("without X") / "med X" ("with X") style options.
_MODIFIER_RE = re.compile(
    r"^(?:extra|utan|med|no|without|with|add|byt|lägg till|tillägg|ingen|inget)\b"
)


def normalise_name(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def classify_item(name: str, unit_price: float) -> str:
    """Return one of: item, zero_price_addon, generic_option, modifier.

    Only ``item`` is recommendable. Rules are deliberately conservative and documented in
    docs/RECOMMENDATION_PIPELINE.md; priced single-ingredient toppings (e.g. "Bacon") are
    NOT removed because they cannot be told apart from real products reliably.
    """
    n = normalise_name(name)
    if unit_price <= 0:
        return "zero_price_addon"
    if _GENERIC_RE.match(n):
        return "generic_option"
    if _MODIFIER_RE.match(n) and len(n.split()) <= 3:
        return "modifier"
    return "item"


# --------------------------------------------------------------------------------------
# Raw loading
# --------------------------------------------------------------------------------------
def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, dtype={"customer_id": str, "vendor_id": str,
                                                 "product_id": str, "chain_id": str,
                                                 "geohash": str})


def load_raw(cfg: Config | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    d = cfg.path("raw_dir")
    return {
        "orders": _read(d / "orders_se.txt"),
        "orders_train": _read(d / "orders_se_train.txt"),
        "orders_test": _read(d / "orders_se_test.txt"),
        "products": _read(d / "products_se.txt"),
        "vendors": _read(d / "vendors_se.txt"),
    }


def parse_day(order_day: pd.Series) -> pd.Series:
    """'11 days' -> 11. A relative day index, NOT a calendar date."""
    return order_day.str.extract(r"^(-?\d+)\s+days?$")[0].astype(int)


def parse_seconds(order_time: pd.Series) -> pd.Series:
    t = order_time.str.split(":", expand=True).astype(int)
    return t[0] * 3600 + t[1] * 60 + t[2]


def build_interactions(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (order, product) with quantity; split label taken from the official files."""
    tr = raw["orders_train"].assign(split="train")
    te = raw["orders_test"].assign(split="test")
    rows = pd.concat([tr, te])
    rows["day"] = parse_day(rows["order_day"])
    rows["seconds"] = parse_seconds(rows["order_time"])
    rows["ts"] = rows["day"].astype(np.int64) * 86400 + rows["seconds"]
    keys = ["order_id", "product_id"]
    agg = (rows.groupby(keys, sort=False)
           .agg(customer_id=("customer_id", "first"), geohash=("geohash", "first"),
                vendor_id=("vendor_id", "first"), day_of_week=("day_of_week", "first"),
                order_time=("order_time", "first"), day=("day", "first"),
                seconds=("seconds", "first"), ts=("ts", "first"), split=("split", "first"),
                quantity=("customer_id", "size"))
           .reset_index())
    return agg.sort_values(["ts", "order_id", "product_id"]).reset_index(drop=True)


def build_products(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = raw["products"].copy()
    p["name"] = p["name"].astype(str).str.strip()
    p["item_kind"] = [classify_item(n, pr) for n, pr in zip(p["name"], p["unit_price"])]
    p["is_recommendable"] = p["item_kind"].eq("item")
    return p.reset_index(drop=True)


def build_vendors(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    v = raw["vendors"].copy()
    v["chain_id"] = v["chain_id"].replace("", np.nan)
    ll = v["geohash"].map(decode_geohash)
    v["lat"] = [a for a, _ in ll]
    v["lon"] = [b for _, b in ll]
    return v.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""
    critical: bool = True


@dataclass
class ValidationReport:
    checks: list[Check] = field(default_factory=list)

    def add(self, name, passed, detail="", critical=True):
        self.checks.append(Check(name, bool(passed), str(detail), critical))

    @property
    def ok(self) -> bool:
        return all(c.passed for c in self.checks if c.critical)

    def to_markdown(self) -> str:
        lines = ["| check | result | detail |", "|---|---|---|"]
        for c in self.checks:
            res = "PASS" if c.passed else ("FAIL" if c.critical else "WARN")
            lines.append(f"| {c.name} | {res} | {c.detail} |")
        return "\n".join(lines)


def validate(raw: dict[str, pd.DataFrame], inter: pd.DataFrame, products: pd.DataFrame,
             vendors: pd.DataFrame, train_end_day: int) -> ValidationReport:
    r = ValidationReport()
    o, tr, te = raw["orders"], raw["orders_train"], raw["orders_test"]
    r.add("train+test rows == all orders rows", len(tr) + len(te) == len(o), f"{len(tr)}+{len(te)} vs {len(o)}")
    r.add("train/test row indices disjoint", len(tr.index.intersection(te.index)) == 0)
    r.add("train ∪ test indices == all indices", tr.index.union(te.index).equals(o.index.sort_values()))
    r.add("train/test order_ids disjoint", len(set(tr.order_id) & set(te.order_id)) == 0)
    r.add("product_id globally unique", products.product_id.is_unique)
    r.add("vendor_id unique", vendors.vendor_id.is_unique)
    r.add("every ordered product exists", inter.product_id.isin(products.product_id).all())
    pv = dict(zip(products.product_id, products.vendor_id))
    r.add("ordered (vendor, product) pair matches catalogue",
          (inter.product_id.map(pv) == inter.vendor_id).all())
    r.add("every ordered vendor exists", inter.vendor_id.isin(vendors.vendor_id).all())
    r.add("every product vendor exists", products.vendor_id.isin(vendors.vendor_id).all())
    tr_days = inter.loc[inter.split == "train", "day"]
    te_days = inter.loc[inter.split == "test", "day"]
    r.add("official split is a global time cut",
          tr_days.max() <= train_end_day < te_days.min(),
          f"train days {tr_days.min()}-{tr_days.max()}, test days {te_days.min()}-{te_days.max()}")
    g = inter.groupby("order_id")
    r.add("one customer / vendor / timestamp per order",
          (g.customer_id.nunique().max() == 1) and (g.vendor_id.nunique().max() == 1) and (g.ts.nunique().max() == 1))
    dow_ok = (inter.drop_duplicates("order_id").assign(m=lambda x: (x.day + 6) % 7 == x.day_of_week).m.all())
    r.add("day_of_week consistent with relative day ((day+6) % 7)", dow_ok, critical=False)
    r.add("unit_price within [0, 1]", products.unit_price.between(0, 1).all(),
          f"min {products.unit_price.min()}, max {products.unit_price.max()}")
    r.add("no missing ids", inter[["customer_id", "order_id", "product_id", "vendor_id"]].notna().all().all())
    return r


# --------------------------------------------------------------------------------------
# Processed IO
# --------------------------------------------------------------------------------------
def save_processed(cfg: Config, inter: pd.DataFrame, products: pd.DataFrame, vendors: pd.DataFrame) -> None:
    out = cfg.path("processed_dir")
    out.mkdir(parents=True, exist_ok=True)
    inter.to_parquet(out / "interactions.parquet", index=False)
    products.to_parquet(out / "products.parquet", index=False)
    vendors.to_parquet(out / "vendors.parquet", index=False)


def processed_available(cfg: Config | None = None) -> bool:
    cfg = cfg or load_config()
    d = cfg.path("processed_dir")
    return all((d / f).exists() for f in ("interactions.parquet", "products.parquet", "vendors.parquet"))


def load_processed(cfg: Config | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = cfg or load_config()
    d = cfg.path("processed_dir")
    return (pd.read_parquet(d / "interactions.parquet"), pd.read_parquet(d / "products.parquet"),
            pd.read_parquet(d / "vendors.parquet"))
