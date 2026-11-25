# PROGRESS

Resumable log for building the two-stage food recommender (see `docs/spec.md`, section 18 overrides).

## Phase plan
| # | Phase | Status |
|---|-------|--------|
| 0 | Setup: git, `.venv` (Python 3.12), dependencies, repo skeleton | done |
| 1 | Data profiling (DHRD Stockholm), ingestion, validation, split analysis | done |
| 2 | SQLite schema (SQLAlchemy) + loader | todo |
| 3 | Evaluation framework + baselines (popularity, content, re-order) | todo |
| 4 | Embeddings (MiniLM vs multilingual), FAISS retrieval, candidate recall | todo |
| 5 | Ranking model (features, negative sampling, training) | todo |
| 6 | Full evaluation: segments, repeat vs new, bootstrap CIs, error analysis | todo |
| 7 | Streamlit app (home, browse, search, recs, cart, checkout, history, prefs, insights) | todo |
| 8 | Tests (unit + integration) | todo |
| 9 | Documentation (docs/*.md, README) | todo |
| 10 | Safety check of tracked files, create private GitHub repo, push | todo |

## Log
- Phase 0: venv `.venv` (Python 3.12.16, torch MPS available, faiss-cpu 1.16), package `foodrec` installed editable, config in `configs/config.yaml`.
- Phase 1: `scripts/01_ingest_and_validate.py` (all 15 checks pass, see `evaluation/data_validation.md`) and `scripts/02_profile_data.py` (`evaluation/data_profile.md`).
  Findings: official split = global time cut (train days 0-75, test 76-89); 13,387 of 46,264 test customers are new; product_id globally unique;
  no referential gaps; 27% catalogue products have price 0 (add-ons); generic options ("Standard", "Stor", "12 bitar") detected; 8 km radius keeps 99.2% orders;
  30.2% of warm-user test rows are exact re-orders.
