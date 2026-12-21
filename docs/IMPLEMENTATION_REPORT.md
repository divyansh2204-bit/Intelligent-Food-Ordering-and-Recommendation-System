# Implementation report

## Scope delivered (spec sections 1–18)

| requirement | status | where |
|---|---|---|
| Real dataset; licence and fields verified | done: DHRD Stockholm, MIT; all fields profiled | `evaluation/data_profile.md`, `data_validation.md` |
| No synthetic interactions | done; app orders stored as simulated | `db.py` CHECK constraints |
| SQLite schema with PK/FK/constraints | done: 6 required tables + `user_preferences` | `docs/DATABASE_DESIGN.md` |
| Popularity, content and re-order baselines | done | `src/foodrec/baselines.py` |
| Sentence-Transformer embeddings, 2 models compared | done; MiniLM-L6 chosen on validation | `evaluation/embedding_selection.json` |
| FAISS index + configurable pool (100) + constraint filters | done (radius, availability, price, cuisine; no dietary data) | `retrieval.py` |
| scikit-learn ranker, defined label, negative sampling, leakage prevention | done | `features.py`, `ranking.py`, `docs/MODEL_TRAINING.md` |
| Chronological validation inside train; official split as test | done | `configs/config.yaml` windows |
| P@K, R@K, NDCG@K, MRR, Candidate Recall@K, bootstrap CIs, segments, repeat vs new | done | `evaluation/EVALUATION_REPORT.md` |
| Cold-start strategies (new / limited / established / new items) | done | `coldstart.py`, `recommender.py` |
| Feature-grounded explanations | done | `explain.py` |
| Streamlit app with the 9 listed pages | done | `app.py` |
| Pipeline scripts, artifacts saved and loaded, no training in the app | done | `scripts/01–09`, `run_pipeline.sh` |
| Tests (unit + integration) | 43 passing | `tests/` |
| Docs + ≥25 interview Q&A | done (30 Q&A) | `docs/` |

## Final results (official test period)

| system | Recall@10 | NDCG@10 | MRR@10 | Cand. Recall@100 |
|---|---|---|---|---|
| Popularity (local) | 0.0620 | 0.0396 | 0.0456 | 0.2436 |
| Content (FAISS) | 0.1016 | 0.0755 | 0.0946 | 0.2171 |
| Re-order | 0.2327 | 0.1959 | 0.2342 | 0.3703 |
| Two-stage + cold-start | 0.2315 | 0.1955 | 0.2359 | 0.3982 |

Against re-order, the two-stage system scores −0.0013 on Recall@10 (significant), −0.0004 on NDCG@10
(not significant) and +0.0017 on MRR@10 (significant). **It does not beat the re-order baseline overall.**
See `docs/EVALUATION_METHODOLOGY.md`.

## Chronology of decisions (and what data each was based on)

1. **Profiling** showed the split is a global time cut with 28.9% new test customers and about 30%
   exact re-orders among warm users, which motivated the re-order baseline and segment reporting.
2. **Embedding choice:** validation candidate recall (MiniLM-L6 0.199 vs multilingual 0.148).
3. **Previous-vendor candidate source:** validation, 0.255 → 0.299 pool recall
   (from development experiments; not saved).
4. **Local geohash popularity:** validation, new-user pool recall 0.110 → 0.232
   (from development experiments; not saved).
5. **Smoke test of the evaluation script on 3,000 test users.** Its retrieval ablation showed FAISS
   hurting the pool. The FAISS cap and re-ordering were then chosen by a **validation** grid search.
6. **First full test run, archived** as `evaluation/archive/v1_global_ranker_*`. The global ranker was
   worse than popularity for new users. A validation check confirmed the same pattern (0.0327 vs
   0.0346) (earlier check, not saved; the saved validation value is 0.0325, ranker_validation.json),
   so the cold-start strategy uses popularity for new users. Both variants are reported.
7. **A determinism bug** in popularity tie-breaking (`argpartition` order depended on K) was found by a
   unit test, fixed, and all results regenerated. The numbers in the docs come from this final run.

The test set was therefore looked at more than once during development. Every design choice was made
on validation numbers, and both the "ranker for all" and "cold-start" variants are published. The
differences between test runs were small (Recall@10 for two-stage 0.2306 → 0.2324 → 0.2315).

## Problems encountered and fixes

| problem | fix |
|---|---|
| egg-info committed in the first commit | untracked; `*.egg-info/` ignored |
| HGB failed on all-NaN columns for a new-user-only model | cold-start feature subset (`COLD_FEATURES`); experiment showed no gain anyway |
| Logistic regression treated the integer cuisine code as numeric | LR drops categorical features |
| Bootstrap memory (1000 × 45k index matrix) | chunked resampling |
| torch + faiss segfault on macOS when semantic search runs in the app | `OMP_NUM_THREADS=1` set at the top of `app.py` (narrower fixes did not work) |
| Non-deterministic popularity ties | lexsort tie-break by catalogue index; test added |

## Known limitations

- Restaurants have no names in DHRD, so they are shown by anonymised id and cuisine.
- Content is name + cuisine only. FAISS adds little candidate recall, and new items get a 0% hit rate.
- Priced toppings remain recommendable.
- Feasibility uses geohash cell centres (about 4.9 km cells), so distances are approximate.
- The app's serving history is all real data (days 0–89). Simulated orders deliberately do not update
  it.
- No screenshots are included. Capturing them would need system permissions; the spec makes them
  optional.

## Suggested next steps

1. Add an item-to-item co-occurrence or ALS candidate source for new-to-user items (79% of targets).
2. Add time-of-day and day-of-week features. Order time exists in the data but is not used yet.
3. Use basket context and complementary items.
4. Try LightGBM's LambdaRank.
5. Evaluate per order (next basket).
6. Run an online experiment.
