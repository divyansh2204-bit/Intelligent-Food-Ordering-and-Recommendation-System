# Recommendation pipeline

`user history / preferences → user representation → candidate retrieval (FAISS + other sources) → ranking model → top-K → explanation → UI`

## 0. Recommendation target and catalogue

- **What is recommended:** individual menu items (DHRD `product_id`) from restaurants that can deliver
  to the request location, meaning the vendor is within `feasibility_km = 8` km of the customer's
  geohash cell centre. 8 km is about the 99th percentile of real customer–vendor distances and keeps
  99.2% of real orders.
- **Recommendable items:** `item_kind == "item"`, which is 78,257 of 111,046 products. Excluded:
  - `zero_price_addon` (price 0: toppings, napkins, sauces inside other products). These are 27.1% of
    the catalogue but 0.1% of ordered units.
  - `generic_option`: the whole name is a size or variant, such as *Small, Standard, Stor, Liten,
    Dubbel, 12 bitar, 30 cm*. These are 1.9% of ordered units; *Standard* alone accounts for 6,178.
  - `modifier`: short *Extra … / Utan … / Med …* names.

  These entries are not meaningful as stand-alone recommendations, so they are also excluded from
  evaluation targets for every system. Priced single-ingredient names (*Bacon*, *Kyckling*) are probably
  toppings too, but they cannot be separated from real dishes without descriptions. They stay in and are
  a documented limitation.
- **Duplicate names:** the same dish name exists at many vendors (e.g. *Coca-Cola Zero 33 cl* at 618).
  They are different products with different vendors, distances and prices, so they are kept distinct.
  The UI always shows the restaurant.

## 1. User representation

- **Users with history:** the user vector is a weighted mean of the embeddings of items the user
  ordered. The weight is Σ exp(−ln2 · age_days / 30) over the user's order lines of that item, which
  combines frequency and recency with a 30-day half-life. The vector is L2-normalised.
- **New users with explicit cuisine preferences (app):** the mean of per-cuisine centroid vectors. Each
  centroid is the popularity-weighted mean embedding of that cuisine's 300 most-ordered items.
- **New users without preferences:** no vector. They get local popularity.

## 2. Embeddings

- **Item text:** `"{product name}. {vendor primary_cuisine}"`. DHRD has no descriptions, so the name
  and cuisine are all the content there is. `chain_id` is an opaque hash and adds no text signal.
- **Models compared on the validation window** (history ≤ day 61, targets days 62–75, 27,786 warm
  users). The criterion is FAISS-only candidate recall@100:

| model | FAISS-only candidate recall@100 | on targets new to the user | full-pool recall (warm), earlier pool design† |
|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | **0.199** | 0.043 | 0.317† |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 0.148 | 0.030 | 0.311† |

  † Measured with the earlier pool design, before the previous-vendor source, local popularity and the
  FAISS cap were added (section 3). These are not the recall figures of the final pool.

  The English MiniLM-L6 model was selected (`evaluation/embedding_selection.json`). This was
  unexpected, because the names are mostly Swedish. A plausible reason is that many ordered dish names
  are international tokens (*Pad Thai, Margherita, Kebabrulle, Coca-Cola Zero*) for which near-exact
  lexical overlap matters more than cross-lingual paraphrase. It is also 5× faster
  (from development experiments; not saved).

## 3. Stage 1: candidate retrieval (`foodrec.retrieval.CandidateGenerator`)

All sources share one boolean constraint mask: delivery radius, availability, optional relative-price
cap, and optional cuisine filter. The pool is filled in this order up to `pool_size = 100`:

| order | source | cap | what it adds |
|---|---|---|---|
| 1 | `hist`: the user's own past items, by frequency × recency | 40 | re-orders, the strongest signal (21% of test targets) |
| 2 | `vendor`: the most popular items at restaurants the user ordered from | 30 (10 per vendor) | new items at familiar restaurants (49% of warm test rows are from a known vendor) |
| 3 | `pop`: local popularity, meaning orders by customers in the same geohash plus 0.05 × global popularity as a tie-break | 20 (100 for new users) | what people nearby order |
| 4 | `faiss`: FAISS inner-product neighbours of the user vector | 10 | semantically similar dishes and new items |
| 5 | top-up with local popularity | until 100 | |

**FAISS index:** `IndexFlatIP` (exact inner product, i.e. cosine on normalised vectors) over the 78,257
item embeddings. `IndexIVFFlat` is supported through `retrieval.index_type: ivf`. At this catalogue size
exact search takes about 15 s for 40k users (from development experiments; not saved), so approximation is not needed. FAISS returns
`faiss_search_k = 600` raw neighbours, which are then filtered by the constraint mask.

### Design changes made on validation data (not on test)

1. **Previous-vendor source added.** Validation candidate recall rose from 0.255 to 0.299 on a 10k-user
   sample (established users: 0.387 → 0.461) (from development experiments; not saved).
2. **Local (geohash) popularity instead of city-wide popularity.** New-user candidate recall rose from
   0.110 to 0.232, and Recall@10 from 0.020 to 0.056
   (from development experiments; not saved).
3. **FAISS capped and re-ordered.** The initial design let similarity-ordered FAISS neighbours fill the
   rest of the pool. On validation, this crowded out better candidates. A grid search over cap
   {0, 10, 30, 100} × order {similarity, popularity} chose a 10-item FAISS slot, where the top-300
   semantic neighbourhood is ordered by local popularity (validation pool recall 0.3834 vs 0.3530
   uncapped) (from development experiments; not saved). On test, the full pool reaches 0.3956. Without FAISS it reaches 0.3936, and the initial
   uncapped design reaches 0.3661.

**Honest consequence:** with only names as content, FAISS contributes little candidate recall. Its role
is (a) semantic search and "similar dishes" in the app, (b) the only route for new items and
preference-based cold start, and (c) the `emb_sim` ranking feature.

### Retrieval ablation (test, 10,000 random users)

| pool | candidate recall |
|---|---|
| full pool (100) | 0.3956 |
| without FAISS | 0.3936 |
| without previous-vendor source | 0.3678 |
| without history source | 0.3620 |
| without popularity | 0.2655 |
| popularity only | 0.2392 |
| full pool, size 50 | 0.3384 |
| full pool, size 200 | 0.4668 |

## 4. Stage 2: ranking (`foodrec.features`, `foodrec.ranking`)

There are 33 features per (request, candidate) pair, all from the point-in-time `History`:

- **Retrieval signals:** `emb_sim` (user vector · item vector), `has_user_vec`, source flags
  (`src_hist`, `src_vendor`, `src_pop`, `src_faiss`), `faiss_rank`.
- **User–item:** `ui_count`, `ui_days_since`, `ui_score` (decayed).
- **User–vendor:** `uv_count`, `uv_days_since`, `uv_score`, `uv_share` (share of the user's orders at
  that vendor).
- **User profile:** `u_cuisine_share` (share of the user's orders in the item's cuisine), `u_n_orders`,
  `u_days_since_last`, `u_mean_price`, `price_diff`.
- **Item (popularity and metadata):** `i_pop_all`, `i_pop_recent` (last 14 days), `i_customers`,
  `i_repeat_ratio`, `i_share_in_vendor`, `i_pop_area` (orders from the request geohash), `i_is_new`,
  `price`.
- **Restaurant:** `v_pop_all`, `v_pop_recent`, `v_n_items`, `v_has_chain`, `distance_km`, `cuisine`
  (categorical).

The model is a `HistGradientBoostingClassifier` that predicts P(item ordered in the next 14 days). See
[MODEL_TRAINING.md](MODEL_TRAINING.md).

## 5. Strategies by segment (`foodrec.coldstart`)

| situation | strategy |
|---|---|
| new user, no preferences | local popularity pool kept in popularity order (no ranker: it lost to popularity for new users on validation, NDCG@10 0.0325 vs 0.0346) |
| new user with preferences (app) | cuisine/price/distance filters + FAISS from the preference vector + local popularity → ranker |
| limited history (1–2 orders) | full pool → ranker |
| established (3+ orders) | full pool → ranker |
| new menu items (no orders) | reachable through FAISS and the preference vector. The app has a dedicated "New on the menu" list ranked by embedding similarity to the user's history or preferences, or by restaurant popularity when there is neither |

## 6. Explanations (`foodrec.explain`)

Each reason is emitted only if the feature value supports it. History-based reasons also require
`u_n_orders > 0`:

- *You ordered this N times before*: `ui_count`
- *From a restaurant you ordered from N times*: `uv_count`
- *Matches your selected cuisine preference (X)*: the item's cuisine is in the saved preferences
- *Similar to items you previously ordered (e.g. "…")*: `emb_sim > 0.5`, with the nearest item taken from the user's actual history
- *You often order X (N% of your orders)*: `u_cuisine_share ≥ 0.25`
- *Popular with customers in your area*: `i_pop_area > 0`
- *New on the menu (no orders in the data yet)*: `i_is_new`
- *Within your relative-price limit*; *About N km away* / *In your delivery area*: `distance_km`

There are no dietary explanations, because there are no dietary attributes.
