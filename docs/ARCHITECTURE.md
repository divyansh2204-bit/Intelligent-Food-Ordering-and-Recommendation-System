# Architecture

## Overview

```
                       OFFLINE (scripts/, run once or on demand)
 data/raw/data_se/*.txt ──01──► data/processed/*.parquet ──03──► data/app.db (SQLite)
                                      │
                                      ├─04─► models/embeddings/<model>.npy   (name + cuisine text, 2 models)
                                      ├─05─► models/selected_embedding.txt    (validation candidate recall)
                                      ├─06─► models/faiss_<model>.index
                                      ├─07─► models/ranker.joblib              (windows A+B inside train)
                                      ├─08─► evaluation/EVALUATION_REPORT.md   (official test period)
                                      └─09─► models/serving/*                  (history over days 0-89)

                       ONLINE (app.py, inference only)
 user + preferences ─► Recommender.recommend()
        │  strategy = coldstart.choose_strategy(n_orders, has_preferences)
        ▼
  Request(customer, geohash, constraints, pref_vector)
        ▼
  Stage 1  CandidateGenerator.generate()  ── constraint mask (radius, availability, price, cuisine)
           history items ∪ previous-vendor items ∪ local popularity ∪ FAISS neighbours  → ≤100 candidates
        ▼
  Stage 2  FeatureBuilder.build() → Ranker.score()   (skipped for new users without preferences)
        ▼
  top-K → explain() → Streamlit UI  ──► cart → db.place_simulated_order()  (is_simulated = 1)
```

There is one Python package, `foodrec`, under `src/`. The scripts and the app are thin layers on top
of it. FastAPI was not used: the app and the models run in one process, and a separate service would
add deployment complexity without a benefit at this scale.

## Modules

| module | responsibility |
|---|---|
| `config` | loads `configs/config.yaml`; time windows; paths relative to the repo root |
| `data` | raw DHRD loading, quantity aggregation, item classification (item / add-on / option / modifier), validation, parquet IO |
| `geo` | geohash decoding and haversine distance |
| `history` | `Catalog` (recommendable items, vendor/cuisine/price arrays, feasibility masks) and `History` (point-in-time statistics up to `history_end`) |
| `embeddings` | Sentence-Transformer encoding (MPS/CUDA/CPU) and the `.npy` cache |
| `retrieval` | FAISS index build/save/load/search; `CandidateGenerator` (stage 1) |
| `features` | `FeatureBuilder`: 33 features per (request, candidate) pair (stage 2 inputs) |
| `ranking` | labels, negative sampling, `Ranker` (HGB or logistic regression), top-K |
| `baselines` | popularity (local), content (FAISS), re-order |
| `coldstart` | segment → strategy mapping |
| `explain` | feature-grounded explanation strings |
| `metrics` | Precision/Recall/NDCG/MRR/HitRate@K, candidate recall, bootstrap CIs |
| `evaluation` | evaluation sets (users, targets, segments, repeat/new splits), scoring, summaries |
| `pipeline` | glue: loading assets, per-window generators, batched two-stage inference |
| `recommender` | serving API for the app (recommend, popular near you, new items, similar items, semantic search) |
| `db` | SQLAlchemy schema and queries; simulated order placement |
| `cart` | pure-Python cart |

## Key design decisions

1. **Point-in-time `History` objects.** Every popularity, user, vendor or area feature is computed from a
   `History` built with `day <= history_end`. Training, validation, test and serving differ only in
   `history_end`. A test checks that appending future rows leaves every feature unchanged.
2. **Retrieval and ranking are separate and reusable.** `CandidateGenerator` knows nothing about the
   ranker. The ranker scores whatever pool it is given. Baselines reuse the same constraint masks.
3. **Explicit constraints are hard filters, applied in retrieval.** These are delivery radius (8 km
   default, which keeps 99.2% of real orders), availability, optional relative-price cap, and optional
   cuisine filter. Nothing about the user's diet or other sensitive attributes is inferred.
4. **Training is separate from inference.** The app loads `joblib`/`npy`/FAISS artifacts with
   `st.cache_resource`. Nothing is trained on page refresh.
5. **Simulated orders are isolated.** They are stored in `orders`/`order_items` with a CHECK constraint
   `is_simulated = 1`. The ML pipeline reads only parquet files built from the raw DHRD data.
6. **OpenMP on macOS.** torch (used for semantic search) and faiss each load an OpenMP runtime, and
   using both in one process segfaults on macOS. `app.py` sets `OMP_NUM_THREADS=1` before any import.

## Performance (Apple Silicon M-series, 16 GB)

Approximate timings (from development experiments; not saved). Two saved runs are the exception: ranker
training took 184.4 s (`evaluation/ranker_validation.json`) and test evaluation took 149.8 s
(`evaluation/results.json`).

| step | time |
|---|---|
| ingest + validate | ~15 s |
| SQLite load (741k interactions) | ~7 s |
| MiniLM-L6 embeddings (78k items, MPS) | ~20 s |
| multilingual MiniLM-L12 embeddings | ~110 s |
| ranker training (2 windows, ~40k users each) | ~3 min (saved run: 184.4 s) |
| test evaluation (45k users, 5 systems, bootstrap) | ~2.5 min |
| app start-up (artifact load) | ~1–2 s |
| one recommendation request | ~30–50 ms |
