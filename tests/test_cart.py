import pytest

from foodrec.cart import Cart


def test_cart_add_update_remove_totals():
    c = Cart()
    c.add("p1", "Margherita", "v1", 0.4)
    c.add("p1", "Margherita", "v1", 0.4, 2)
    c.add("p5", "Pad Thai", "v2", 0.5)
    assert c.n_items == 4
    assert c.total == pytest.approx(1.7)
    assert c.vendor_totals() == {"v1": pytest.approx(1.2), "v2": pytest.approx(0.5)}
    c.update("p1", 1)
    assert c.total == pytest.approx(0.9)
    c.update("p5", 0)  # zero removes
    assert list(c.lines) == ["p1"]
    c.remove("p1")
    assert c.is_empty() and c.total == 0


def test_cart_validation_and_cap():
    c = Cart(max_quantity=5)
    with pytest.raises(ValueError):
        c.add("p1", "x", "v1", 0.4, 0)
    with pytest.raises(ValueError):
        c.add("p1", "x", "v1", -1.0)
    with pytest.raises(KeyError):
        c.update("nope", 1)
    c.add("p1", "x", "v1", 0.4, 10)
    assert c.lines["p1"].quantity == 5
    assert c.as_order_lines() == [{"product_id": "p1", "quantity": 5}]
