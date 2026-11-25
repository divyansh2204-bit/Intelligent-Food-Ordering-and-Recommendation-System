"""SQLite schema (SQLAlchemy 2.0) and data-access helpers for the simulated ordering app.

Design rules
- Real DHRD orders live in ``user_interactions`` (source='dhrd'). They are the only data the
  training / evaluation pipeline uses, and that pipeline reads parquet files, not this database.
- Orders placed in the Streamlit app live in ``orders`` / ``order_items`` with
  ``is_simulated = 1`` enforced by a CHECK constraint. They are never read by training/evaluation.
- No payments: an order only records items, quantities and relative prices.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
from sqlalchemy import (Boolean, CheckConstraint, Float, ForeignKey, Integer, String, UniqueConstraint,
                        create_engine, event, func, or_, select)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

ITEM_KINDS = ("item", "zero_price_addon", "generic_option", "modifier")


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    customer_id: Mapped[str] = mapped_column(String, primary_key=True)
    home_geohash: Mapped[str | None] = mapped_column(String(12))
    is_dataset_user: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    n_dataset_orders: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    __table_args__ = (CheckConstraint("n_dataset_orders >= 0", name="ck_users_n_orders"),)


class Restaurant(Base):
    __tablename__ = "restaurants"
    vendor_id: Mapped[str] = mapped_column(String, primary_key=True)
    chain_id: Mapped[str | None] = mapped_column(String)
    geohash: Mapped[str] = mapped_column(String(12), nullable=False)
    lat: Mapped[float] = mapped_column(Float, nullable=False)
    lon: Mapped[float] = mapped_column(Float, nullable=False)
    primary_cuisine: Mapped[str] = mapped_column(String, nullable=False, index=True)
    items: Mapped[list["MenuItem"]] = relationship(back_populates="restaurant")


class MenuItem(Base):
    __tablename__ = "menu_items"
    product_id: Mapped[str] = mapped_column(String, primary_key=True)
    vendor_id: Mapped[str] = mapped_column(ForeignKey("restaurants.vendor_id"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    relative_price: Mapped[float] = mapped_column(Float, nullable=False)
    item_kind: Mapped[str] = mapped_column(String, nullable=False)
    is_recommendable: Mapped[bool] = mapped_column(Boolean, nullable=False)
    # DHRD has no availability signal; every item is treated as available. Kept as a column so
    # the availability filter in retrieval is real and testable.
    is_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    restaurant: Mapped[Restaurant] = relationship(back_populates="items")
    __table_args__ = (
        CheckConstraint("relative_price >= 0 AND relative_price <= 1", name="ck_menu_price"),
        CheckConstraint("item_kind IN ('item','zero_price_addon','generic_option','modifier')", name="ck_menu_kind"),
    )


class UserInteraction(Base):
    """A real (order, product) row from DHRD."""
    __tablename__ = "user_interactions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("users.customer_id"), nullable=False, index=True)
    dataset_order_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    product_id: Mapped[str] = mapped_column(ForeignKey("menu_items.product_id"), nullable=False)
    vendor_id: Mapped[str] = mapped_column(ForeignKey("restaurants.vendor_id"), nullable=False)
    geohash: Mapped[str] = mapped_column(String(12), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    relative_day: Mapped[int] = mapped_column(Integer, nullable=False)
    order_time: Mapped[str] = mapped_column(String(8), nullable=False)
    day_of_week: Mapped[int] = mapped_column(Integer, nullable=False)
    split: Mapped[str] = mapped_column(String(5), nullable=False)
    source: Mapped[str] = mapped_column(String, nullable=False, default="dhrd")
    __table_args__ = (
        UniqueConstraint("dataset_order_id", "product_id", name="uq_interaction_order_product"),
        CheckConstraint("quantity > 0", name="ck_inter_qty"),
        CheckConstraint("split IN ('train','test')", name="ck_inter_split"),
        CheckConstraint("source = 'dhrd'", name="ck_inter_source"),
        CheckConstraint("day_of_week BETWEEN 0 AND 6", name="ck_inter_dow"),
    )


class Order(Base):
    """A simulated order placed in the app. One order per restaurant, like real delivery orders."""
    __tablename__ = "orders"
    order_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("users.customer_id"), nullable=False, index=True)
    vendor_id: Mapped[str] = mapped_column(ForeignKey("restaurants.vendor_id"), nullable=False)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False, default="placed")
    is_simulated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    total_relative_price: Mapped[float] = mapped_column(Float, nullable=False)
    items: Mapped[list["OrderItem"]] = relationship(back_populates="order", cascade="all, delete-orphan")
    __table_args__ = (
        CheckConstraint("is_simulated = 1", name="ck_orders_simulated"),
        CheckConstraint("status IN ('placed','cancelled')", name="ck_orders_status"),
        CheckConstraint("total_relative_price >= 0", name="ck_orders_total"),
    )


class OrderItem(Base):
    __tablename__ = "order_items"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.order_id", ondelete="CASCADE"), nullable=False, index=True)
    product_id: Mapped[str] = mapped_column(ForeignKey("menu_items.product_id"), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_relative_price: Mapped[float] = mapped_column(Float, nullable=False)
    order: Mapped[Order] = relationship(back_populates="items")
    __table_args__ = (
        UniqueConstraint("order_id", "product_id", name="uq_order_item"),
        CheckConstraint("quantity > 0", name="ck_order_item_qty"),
        CheckConstraint("unit_relative_price >= 0", name="ck_order_item_price"),
    )


class UserPreference(Base):
    """Explicit preferences set in the app. Only attributes the data supports (no dietary fields)."""
    __tablename__ = "user_preferences"
    customer_id: Mapped[str] = mapped_column(ForeignKey("users.customer_id"), primary_key=True)
    cuisines: Mapped[str] = mapped_column(String, nullable=False, default="")  # comma-separated
    max_relative_price: Mapped[float | None] = mapped_column(Float)
    max_distance_km: Mapped[float | None] = mapped_column(Float)
    location_geohash: Mapped[str | None] = mapped_column(String(12))
    updated_at: Mapped[str] = mapped_column(String, nullable=False)
    __table_args__ = (
        CheckConstraint("max_relative_price IS NULL OR (max_relative_price >= 0 AND max_relative_price <= 1)",
                        name="ck_pref_price"),
        CheckConstraint("max_distance_km IS NULL OR max_distance_km > 0", name="ck_pref_dist"),
    )


# --------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------
def make_engine(db_path: str | Path) -> Engine:
    url = "sqlite://" if str(db_path) == ":memory:" else f"sqlite:///{db_path}"
    eng = create_engine(url, future=True)

    @event.listens_for(eng, "connect")
    def _fk_on(dbapi_conn, _):  # SQLite needs foreign keys switched on per connection
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    return eng


def create_schema(engine: Engine, drop: bool = False) -> None:
    if drop:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_dataset(engine: Engine, inter: pd.DataFrame, products: pd.DataFrame, vendors: pd.DataFrame) -> dict:
    """Bulk-load processed DHRD frames into an empty schema."""
    rest = vendors[["vendor_id", "chain_id", "geohash", "lat", "lon", "primary_cuisine"]]
    menu = products.rename(columns={"unit_price": "relative_price"})[
        ["product_id", "vendor_id", "name", "relative_price", "item_kind", "is_recommendable"]].assign(is_available=True)
    last_gh = inter.sort_values("ts").groupby("customer_id").geohash.last()
    n_orders = inter.groupby("customer_id").order_id.nunique()
    users = pd.DataFrame({"customer_id": last_gh.index, "home_geohash": last_gh.values,
                          "is_dataset_user": True, "n_dataset_orders": n_orders.reindex(last_gh.index).values})
    ui = inter.rename(columns={"order_id": "dataset_order_id", "day": "relative_day"})[
        ["customer_id", "dataset_order_id", "product_id", "vendor_id", "geohash", "quantity",
         "relative_day", "order_time", "day_of_week", "split"]].assign(source="dhrd")
    with engine.begin() as conn:
        for name, df in [("restaurants", rest), ("menu_items", menu), ("users", users), ("user_interactions", ui)]:
            df.to_sql(name, conn, if_exists="append", index=False, chunksize=20000, method=None)
    return {"restaurants": len(rest), "menu_items": len(menu), "users": len(users), "user_interactions": len(ui)}


# --------------------------------------------------------------------------------------
# Queries used by the app
# --------------------------------------------------------------------------------------
def list_restaurants(s: Session, cuisine: str | None = None) -> pd.DataFrame:
    q = (select(Restaurant.vendor_id, Restaurant.primary_cuisine, Restaurant.chain_id, Restaurant.geohash,
                func.count(MenuItem.product_id).label("n_items"))
         .join(MenuItem, MenuItem.vendor_id == Restaurant.vendor_id)
         .where(MenuItem.is_recommendable.is_(True))
         .group_by(Restaurant.vendor_id))
    if cuisine:
        q = q.where(Restaurant.primary_cuisine == cuisine)
    return pd.DataFrame(s.execute(q).all(), columns=["vendor_id", "primary_cuisine", "chain_id", "geohash", "n_items"])


def list_cuisines(s: Session) -> list[str]:
    return [r[0] for r in s.execute(select(Restaurant.primary_cuisine).distinct().order_by(Restaurant.primary_cuisine))]


def get_menu(s: Session, vendor_id: str, include_options: bool = False) -> pd.DataFrame:
    q = select(MenuItem.product_id, MenuItem.name, MenuItem.relative_price, MenuItem.item_kind,
               MenuItem.is_available).where(MenuItem.vendor_id == vendor_id).order_by(MenuItem.name)
    if not include_options:
        q = q.where(MenuItem.is_recommendable.is_(True))
    return pd.DataFrame(s.execute(q).all(), columns=["product_id", "name", "relative_price", "item_kind", "is_available"])


def search_items(s: Session, text: str = "", cuisines: Iterable[str] = (), max_price: float | None = None,
                 vendor_id: str | None = None, limit: int = 200) -> pd.DataFrame:
    q = (select(MenuItem.product_id, MenuItem.name, MenuItem.relative_price, MenuItem.vendor_id,
                Restaurant.primary_cuisine)
         .join(Restaurant).where(MenuItem.is_recommendable.is_(True), MenuItem.is_available.is_(True)))
    text = (text or "").strip()
    if text:
        like = f"%{text}%"
        q = q.where(or_(MenuItem.name.ilike(like), Restaurant.primary_cuisine.ilike(like)))
    cuisines = list(cuisines)
    if cuisines:
        q = q.where(Restaurant.primary_cuisine.in_(cuisines))
    if max_price is not None:
        q = q.where(MenuItem.relative_price <= max_price)
    if vendor_id:
        q = q.where(MenuItem.vendor_id == vendor_id)
    q = q.order_by(MenuItem.name).limit(limit)
    return pd.DataFrame(s.execute(q).all(), columns=["product_id", "name", "relative_price", "vendor_id", "primary_cuisine"])


def get_items(s: Session, product_ids: Iterable[str]) -> pd.DataFrame:
    ids = list(product_ids)
    if not ids:
        return pd.DataFrame(columns=["product_id", "name", "relative_price", "vendor_id", "primary_cuisine", "is_available"])
    q = (select(MenuItem.product_id, MenuItem.name, MenuItem.relative_price, MenuItem.vendor_id,
                Restaurant.primary_cuisine, MenuItem.is_available)
         .join(Restaurant).where(MenuItem.product_id.in_(ids)))
    return pd.DataFrame(s.execute(q).all(), columns=["product_id", "name", "relative_price", "vendor_id", "primary_cuisine", "is_available"])


def get_user(s: Session, customer_id: str) -> User | None:
    return s.get(User, customer_id)


def ensure_app_user(s: Session, customer_id: str, geohash: str | None) -> User:
    """Create an app-only guest profile (no dataset history). Never used for training/evaluation."""
    u = s.get(User, customer_id)
    if u is None:
        u = User(customer_id=customer_id, home_geohash=geohash, is_dataset_user=False, n_dataset_orders=0)
        s.add(u)
        s.commit()
    return u


def dataset_history(s: Session, customer_id: str, limit: int = 200) -> pd.DataFrame:
    q = (select(UserInteraction.dataset_order_id, UserInteraction.relative_day, UserInteraction.order_time,
                UserInteraction.product_id, MenuItem.name, UserInteraction.quantity, UserInteraction.vendor_id,
                Restaurant.primary_cuisine, MenuItem.relative_price)
         .join(MenuItem, MenuItem.product_id == UserInteraction.product_id)
         .join(Restaurant, Restaurant.vendor_id == UserInteraction.vendor_id)
         .where(UserInteraction.customer_id == customer_id)
         .order_by(UserInteraction.relative_day.desc(), UserInteraction.order_time.desc()).limit(limit))
    return pd.DataFrame(s.execute(q).all(), columns=["dataset_order_id", "relative_day", "order_time", "product_id", "name",
                                                     "quantity", "vendor_id", "primary_cuisine", "relative_price"])


def get_preferences(s: Session, customer_id: str) -> dict:
    p = s.get(UserPreference, customer_id)
    if p is None:
        return {"cuisines": [], "max_relative_price": None, "max_distance_km": None, "location_geohash": None}
    return {"cuisines": [c for c in p.cuisines.split(",") if c], "max_relative_price": p.max_relative_price,
            "max_distance_km": p.max_distance_km, "location_geohash": p.location_geohash}


def save_preferences(s: Session, customer_id: str, cuisines: Iterable[str], max_relative_price: float | None = None,
                     max_distance_km: float | None = None, location_geohash: str | None = None) -> None:
    p = s.get(UserPreference, customer_id) or UserPreference(customer_id=customer_id)
    p.cuisines = ",".join(sorted(set(cuisines)))
    p.max_relative_price = max_relative_price
    p.max_distance_km = max_distance_km
    p.location_geohash = location_geohash
    p.updated_at = _now()
    s.add(p)
    s.commit()


def place_simulated_order(s: Session, customer_id: str, lines: list[dict]) -> list[int]:
    """Create one simulated order per vendor from cart lines [{product_id, quantity}].

    Prices are re-read from ``menu_items`` (never trusted from the client). No payment happens.
    """
    if not lines:
        raise ValueError("cart is empty")
    if s.get(User, customer_id) is None:
        raise ValueError(f"unknown customer {customer_id}")
    qty: dict[str, int] = {}
    for ln in lines:
        q = int(ln["quantity"])
        if q <= 0:
            raise ValueError("quantity must be positive")
        qty[ln["product_id"]] = qty.get(ln["product_id"], 0) + q
    items = {m.product_id: m for m in s.scalars(select(MenuItem).where(MenuItem.product_id.in_(list(qty))))}
    missing = set(qty) - set(items)
    if missing:
        raise ValueError(f"unknown products: {sorted(missing)}")
    unavailable = [p for p, m in items.items() if not m.is_available]
    if unavailable:
        raise ValueError(f"unavailable products: {unavailable}")
    by_vendor: dict[str, list[str]] = {}
    for pid in qty:
        by_vendor.setdefault(items[pid].vendor_id, []).append(pid)
    ids = []
    created = _now()
    for vendor, pids in sorted(by_vendor.items()):
        total = round(sum(items[p].relative_price * qty[p] for p in pids), 6)
        o = Order(customer_id=customer_id, vendor_id=vendor, created_at=created, status="placed",
                  is_simulated=True, total_relative_price=total)
        o.items = [OrderItem(product_id=p, quantity=qty[p], unit_relative_price=items[p].relative_price) for p in pids]
        s.add(o)
        s.flush()
        ids.append(o.order_id)
    s.commit()
    return ids


def simulated_orders(s: Session, customer_id: str) -> pd.DataFrame:
    q = (select(Order.order_id, Order.created_at, Order.vendor_id, Restaurant.primary_cuisine, Order.status,
                Order.total_relative_price, OrderItem.product_id, MenuItem.name, OrderItem.quantity,
                OrderItem.unit_relative_price)
         .join(OrderItem, OrderItem.order_id == Order.order_id)
         .join(MenuItem, MenuItem.product_id == OrderItem.product_id)
         .join(Restaurant, Restaurant.vendor_id == Order.vendor_id)
         .where(Order.customer_id == customer_id).order_by(Order.order_id.desc()))
    return pd.DataFrame(s.execute(q).all(), columns=["order_id", "created_at", "vendor_id", "primary_cuisine", "status",
                                                     "total_relative_price", "product_id", "name", "quantity",
                                                     "unit_relative_price"])
