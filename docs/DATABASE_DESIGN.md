# Database design (SQLite + SQLAlchemy 2.0)

The schema is defined in `src/foodrec/db.py` and built by `scripts/03_build_database.py` into
`data/app.db` (git-ignored). Foreign keys are switched on per connection (`PRAGMA foreign_keys=ON`).

```
restaurants 1───* menu_items
     │                 │
     │                 ├──* user_interactions *───1 users      (real DHRD order lines)
     │                 └──* order_items *───1 orders *───1 users (simulated app orders)
     └──────────────────────────────* orders
users 1───0..1 user_preferences
```

## Tables

### `users`
| column | type | notes |
|---|---|---|
| customer_id | TEXT PK | anonymised DHRD id, or `guest-new-user` for the app-only guest |
| home_geohash | TEXT | last geohash seen in the data |
| is_dataset_user | BOOL NOT NULL | false only for app-created profiles |
| n_dataset_orders | INT NOT NULL | CHECK ≥ 0 |

### `restaurants`
| column | type | notes |
|---|---|---|
| vendor_id | TEXT PK | DHRD has no restaurant names |
| chain_id | TEXT NULL | empty for 63% of vendors |
| geohash, lat, lon | TEXT, REAL, REAL | cell centre of the 5-character geohash |
| primary_cuisine | TEXT NOT NULL, indexed | the only cuisine information in DHRD |

### `menu_items`
| column | type | notes |
|---|---|---|
| product_id | TEXT PK | verified globally unique (not only within a vendor) |
| vendor_id | FK → restaurants | |
| name | TEXT NOT NULL | multilingual |
| relative_price | REAL | CHECK 0 ≤ price ≤ 1; scaled value, **not a currency** |
| item_kind | TEXT | CHECK IN ('item','zero_price_addon','generic_option','modifier') |
| is_recommendable | BOOL | true only for `item` |
| is_available | BOOL | DHRD has no availability signal, so it defaults to true; the column makes the availability filter real and testable |

### `user_interactions` (real DHRD order lines)
| column | type | notes |
|---|---|---|
| id | INT PK | |
| customer_id | FK → users | |
| dataset_order_id | INT, indexed | DHRD `order_id` |
| product_id, vendor_id | FKs | |
| geohash | TEXT | customer location of that order |
| quantity | INT | CHECK > 0 (duplicate DHRD rows within an order are aggregated) |
| relative_day, order_time, day_of_week | INT, TEXT, INT | relative day index, not a date; CHECK dow 0–6 |
| split | TEXT | CHECK IN ('train','test'), taken from the official files |
| source | TEXT | CHECK = 'dhrd' (app activity can never be stored here) |

UNIQUE(dataset_order_id, product_id).

### `orders` (simulated)
| column | type | notes |
|---|---|---|
| order_id | INT PK autoincrement | |
| customer_id | FK → users | |
| vendor_id | FK → restaurants | one order per restaurant, like real delivery orders |
| created_at | TEXT | wall-clock time of the simulation (UTC ISO-8601) |
| status | TEXT | CHECK IN ('placed','cancelled') |
| is_simulated | BOOL | **CHECK is_simulated = 1** |
| total_relative_price | REAL | CHECK ≥ 0 |

### `order_items`
| column | type | notes |
|---|---|---|
| id | INT PK | |
| order_id | FK → orders ON DELETE CASCADE | |
| product_id | FK → menu_items | |
| quantity | INT | CHECK > 0 |
| unit_relative_price | REAL | CHECK ≥ 0; copied from `menu_items` at checkout (client prices are never trusted) |

UNIQUE(order_id, product_id).

### `user_preferences` (added table, justified)
The app needs explicit preferences for cold start, and they must persist across sessions. Only
attributes the data supports are stored: `cuisines` (comma-separated), `max_relative_price` (CHECK in
[0, 1]), `max_distance_km` (CHECK > 0), `location_geohash` and `updated_at`. There are **no dietary
fields**, because DHRD has no dietary attributes.

## Checkout logic (`place_simulated_order`)
1. Reject an empty cart, an unknown customer, unknown products, non-positive quantities and unavailable
   items.
2. Merge duplicate lines.
3. Re-read prices from `menu_items`.
4. Group by restaurant and create one `orders` row (with its `order_items`) per restaurant in a single
   transaction.
5. Return the new order ids. No payment step exists.

## Separation from ML
Training, validation and test data come from `data/processed/interactions.parquet`, which is built only
from the raw DHRD files. Nothing in the ML pipeline queries `orders` or `order_items`. An integration
test checks that placing simulated orders leaves recommendations unchanged.
