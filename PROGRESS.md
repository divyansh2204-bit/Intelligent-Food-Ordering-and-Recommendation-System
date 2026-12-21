# PROGRESS

Resumable log for building the two-stage food recommender (see `docs/spec.md`, section 18 overrides).

## Phase plan
| # | Phase | Status |
|---|-------|--------|
| 0 | Setup: git, `.venv` (Python 3.12), dependencies, repo skeleton | done |
| 1 | Data profiling (DHRD Stockholm), ingestion, validation, split analysis | done |
| 2 | SQLite schema (SQLAlchemy) + loader | done |
| 3 | Evaluation framework + baselines (popularity, content, re-order) | done |
| 4 | Embeddings (MiniLM vs multilingual), FAISS retrieval, candidate recall | done |
| 5 | Ranking model (features, negative sampling, training) | done |
| 6 | Full evaluation: segments, repeat vs new, bootstrap CIs, error analysis | done |
| 7 | Streamlit app (home, browse, search, recs, cart, checkout, history, prefs, insights) | done |
| 8 | Tests (unit + integration) | done |
| 9 | Documentation (docs/*.md, README) | done |
| 10 | Safety check of tracked files, create private GitHub repo, push | done |

## Log
- Phase 0: venv `.venv` (Python 3.12.16, torch MPS available, faiss-cpu 1.16), package `foodrec` installed editable, config in `configs/config.yaml`.
- Phase 1: `scripts/01_ingest_and_validate.py` (all 15 checks pass, see `evaluation/data_validation.md`) and `scripts/02_profile_data.py` (`evaluation/data_profile.md`).
  Findings: official split = global time cut (train days 0-75, test 76-89); 13,387 of 46,264 test customers are new; product_id globally unique;
  no referential gaps; 27% catalogue products have price 0 (add-ons); generic options ("Standard", "Stor", "12 bitar") detected; 8 km radius keeps 99.2% orders;
  30.2% of warm-user test rows are exact re-orders.
- Phase 2: SQLAlchemy schema `src/foodrec/db.py` (users, restaurants, menu_items, user_interactions, orders, order_items, user_preferences); `scripts/03_build_database.py` -> `data/app.db`.
- Phase 3-6: metrics, baselines (popularity=local geohash popularity, content=FAISS, re-order), retrieval (hist/vendor/pop/FAISS), features, ranker, evaluation.
  - Embedding selection (validation): all-MiniLM-L6-v2 0.199 vs multilingual 0.148 FAISS-only candidate recall@100 -> MiniLM chosen.
  - Pool composition tuned on validation: FAISS capped to 10 and its neighbourhood ordered by local popularity (uncapped similarity FAISS hurt recall).
  - Ranker: HGB vs LogReg on validation (selected by NDCG@10); final refit on windows A+B.
  - New users: ranker did not beat popularity on validation -> cold-start strategy = popularity (`foodrec.coldstart`).
    NOTE: this experiment was motivated after seeing the first test run (archived in `evaluation/archive/v1_*`); the decision used validation numbers.
  - TEST, earlier run, superseded by the phase 9 results below (kept as history) (45,359 users): two-stage+cold-start ties re-order on Recall@10 (-0.0003 n.s.) / NDCG@10 (+0.0007 n.s.), wins MRR@10 (+0.0030) and new-to-user recall, loses repeat recall.
- Next: Streamlit app (phase 7), tests (8), docs (9), push (10).
- Phase 7: `app.py` (9 pages) + `src/foodrec/recommender.py` + `scripts/09_build_serving_artifacts.py`. All pages smoke-tested with streamlit AppTest;
  torch+faiss macOS segfault fixed via OMP_NUM_THREADS=1 in app.py.
- Phase 8: 43 tests passing (unit on toy fixture + integration on real data/artifacts). Found and fixed non-deterministic popularity ties; all results regenerated.
- Phase 9: README + 8 docs. Final TEST numbers: two-stage+cold-start Recall@10 0.2315 vs re-order 0.2327 (-0.0013, sig.), NDCG@10 tie, MRR@10 +0.0017 (sig.).
  DB rebuilt clean (no simulated test orders).
- Next: phase 10 (tracked-file safety check, create private repo `Intelligent-Food-Ordering-and-Recommendation-System`, push).
- Phase 10: safety grep printed nothing; private repo https://github.com/divyansh2204-bit/Intelligent-Food-Ordering-and-Recommendation-System created and `main` pushed.
- All phases complete. Possible follow-ups: collaborative (co-occurrence/ALS) candidate source, time-of-day features, LambdaRank.
