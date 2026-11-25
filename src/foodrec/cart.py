"""Shopping cart (pure Python, no I/O) for the simulated ordering flow. Prices are relative units."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CartLine:
    product_id: str
    name: str
    vendor_id: str
    unit_relative_price: float
    quantity: int = 1

    @property
    def line_total(self) -> float:
        return round(self.unit_relative_price * self.quantity, 6)


@dataclass
class Cart:
    lines: dict[str, CartLine] = field(default_factory=dict)
    max_quantity: int = 50

    def add(self, product_id: str, name: str, vendor_id: str, unit_relative_price: float, quantity: int = 1) -> None:
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        if unit_relative_price < 0:
            raise ValueError("price must be non-negative")
        if product_id in self.lines:
            self.update(product_id, self.lines[product_id].quantity + quantity)
        else:
            self.lines[product_id] = CartLine(product_id, name, vendor_id, float(unit_relative_price),
                                              min(quantity, self.max_quantity))

    def update(self, product_id: str, quantity: int) -> None:
        if product_id not in self.lines:
            raise KeyError(product_id)
        if quantity <= 0:
            self.remove(product_id)
        else:
            self.lines[product_id].quantity = min(int(quantity), self.max_quantity)

    def remove(self, product_id: str) -> None:
        self.lines.pop(product_id, None)

    def clear(self) -> None:
        self.lines.clear()

    @property
    def n_items(self) -> int:
        return sum(l.quantity for l in self.lines.values())

    @property
    def total(self) -> float:
        return round(sum(l.line_total for l in self.lines.values()), 6)

    def by_vendor(self) -> dict[str, list[CartLine]]:
        out: dict[str, list[CartLine]] = {}
        for l in self.lines.values():
            out.setdefault(l.vendor_id, []).append(l)
        return out

    def vendor_totals(self) -> dict[str, float]:
        return {v: round(sum(l.line_total for l in ls), 6) for v, ls in self.by_vendor().items()}

    def as_order_lines(self) -> list[dict]:
        return [{"product_id": l.product_id, "quantity": l.quantity} for l in self.lines.values()]

    def is_empty(self) -> bool:
        return not self.lines
