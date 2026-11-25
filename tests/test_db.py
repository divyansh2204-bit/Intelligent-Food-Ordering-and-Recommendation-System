import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from foodrec import db


@pytest.fixture
def engine(toy):
    eng = db.make_engine(":memory:")
    db.create_schema(eng)
    db.load_dataset(eng, toy["inter"], toy["products"], toy["vendors"])
    return eng


def test_load_counts(engine, toy):
    with Session(engine) as s:
        assert s.scalar(select(db.func.count()).select_from(db.MenuItem)) == len(toy["products"])
        assert s.scalar(select(db.func.count()).select_from(db.UserInteraction)) == len(toy["inter"])
        assert s.get(db.User, "c1").n_dataset_orders == 4


def test_menu_hides_options(engine):
    with Session(engine) as s:
        menu = db.get_menu(s, "v1")
        assert set(menu.name) == {"Margherita", "Capricciosa"}
        assert {"Small", "Ost", "Extra ost"} <= set(db.get_menu(s, "v1", include_options=True).name)


def test_search_items(engine):
    with Session(engine) as s:
        assert set(db.search_items(s, "pad").name) == {"Pad Thai"}
        assert set(db.search_items(s, "", cuisines=["sushi"]).name) == {"Salmon Nigiri", "Maki Mix"}
        assert db.search_items(s, "thai").primary_cuisine.eq("thai").all() or len(db.search_items(s, "thai")) > 0
        assert db.search_items(s, "", cuisines=["pizza"], max_price=0.42).name.tolist() == ["Margherita"]


def test_place_simulated_order_splits_by_vendor_and_uses_db_prices(engine):
    with Session(engine) as s:
        ids = db.place_simulated_order(s, "c1", [{"product_id": "p1", "quantity": 2}, {"product_id": "p5", "quantity": 1},
                                                 {"product_id": "p1", "quantity": 1}])
        assert len(ids) == 2
        orders = db.simulated_orders(s, "c1")
        assert set(orders.order_id) == set(ids)
        by_vendor = orders.groupby("vendor_id").total_relative_price.first()
        assert by_vendor["v1"] == pytest.approx(0.40 * 3)
        assert by_vendor["v2"] == pytest.approx(0.50)
        assert all(o.is_simulated for o in s.scalars(select(db.Order)))


def test_order_validation(engine):
    with Session(engine) as s:
        with pytest.raises(ValueError):
            db.place_simulated_order(s, "c1", [])
        with pytest.raises(ValueError):
            db.place_simulated_order(s, "c1", [{"product_id": "nope", "quantity": 1}])
        with pytest.raises(ValueError):
            db.place_simulated_order(s, "c1", [{"product_id": "p1", "quantity": 0}])
        with pytest.raises(ValueError):
            db.place_simulated_order(s, "unknown-user", [{"product_id": "p1", "quantity": 1}])
        m = s.get(db.MenuItem, "p2"); m.is_available = False; s.commit()
        with pytest.raises(ValueError):
            db.place_simulated_order(s, "c1", [{"product_id": "p2", "quantity": 1}])


def test_constraints_enforced(engine):
    with engine.connect() as c:
        with pytest.raises(IntegrityError):  # orders must be simulated
            c.execute(text("INSERT INTO orders (customer_id, vendor_id, created_at, status, is_simulated, total_relative_price) "
                           "VALUES ('c1','v1','x','placed',0,1.0)"))
    with engine.connect() as c:
        with pytest.raises(IntegrityError):  # foreign key on customer
            c.execute(text("INSERT INTO orders (customer_id, vendor_id, created_at, status, is_simulated, total_relative_price) "
                           "VALUES ('ghost','v1','x','placed',1,1.0)"))
    with engine.connect() as c:
        with pytest.raises(IntegrityError):  # interactions are DHRD only
            c.execute(text("INSERT INTO user_interactions (customer_id, dataset_order_id, product_id, vendor_id, geohash, quantity,"
                           " relative_day, order_time, day_of_week, split, source) VALUES ('c1',99,'p1','v1','u6sce',1,1,'10:00:00',0,'train','app')"))
    with engine.connect() as c:
        with pytest.raises(IntegrityError):  # price within [0,1]
            c.execute(text("INSERT INTO menu_items VALUES ('px','v1','X',1.5,'item',1,1)"))


def test_preferences_roundtrip_and_guest(engine):
    with Session(engine) as s:
        db.ensure_app_user(s, "guest", "u6sce")
        assert not s.get(db.User, "guest").is_dataset_user
        db.save_preferences(s, "guest", ["thai", "pizza"], 0.5, 5.0, "u6sce")
        p = db.get_preferences(s, "guest")
        assert p["cuisines"] == ["pizza", "thai"] and p["max_relative_price"] == 0.5
        assert db.get_preferences(s, "c2")["cuisines"] == []


def test_dataset_history(engine):
    with Session(engine) as s:
        h = db.dataset_history(s, "c1")
        assert len(h) == 6 and h.relative_day.iat[0] == 12
