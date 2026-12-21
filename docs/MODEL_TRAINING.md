# Model training

Script: `scripts/07_train_ranker.py`. Output: `models/ranker.joblib` and `evaluation/ranker_validation.json`.

## Time windows (all inside the official train period, days 0–75)

| window | history (features) | targets (labels) | use |
|---|---|---|---|
| A `ranker_train` | days 0–47 | days 48–61 | fit candidate models |
| B `validation` | days 0–61 | days 62–75 | choose the model and the new-user strategy; report validation metrics |
| final fit | A + B samples | | the saved model |
| test (official) | days 0–75 | days 76–89 | `scripts/08_evaluate.py` only |

Each window mirrors the test setting: a 14-day target window right after the history cut. Features for
a window come from a `History(history_end)` that cannot see later rows. In particular, the popularity
features `i_pop_all`, `i_pop_recent`, `i_pop_area`, `v_pop_*` and `i_repeat_ratio` are recomputed per
window, so no training row uses popularity from its own label period or later.

## Label

`label = 1` if the candidate item is among the distinct recommendable items the customer ordered during
the window's target period, else `0`. Users with no recommendable target are not part of that window.

## Negative sampling

- The ranker only ever scores retrieved candidates, so it is trained on them. Negatives are candidates
  from the same user's retrieval pool that were not ordered. These are **hard negatives**: items the
  user plausibly could have ordered, from restaurants they know or that are popular nearby.
- Per user: keep all positives, then sample uniformly without replacement
  `max(10, 10 × n_positives)` pool negatives (`ranker.negatives_per_positive = 10`).
- Users whose pool contains no positive are dropped. They carry no ranking signal, but they still count
  in evaluation.
- With implicit feedback, a negative means "not ordered in this window", not "disliked".
- Result: window A has 438,035 sampled rows (40,340 users with targets) and window B 432,612 (40,478
  users; its full pools hold 4,026,200 candidate rows). The final fit uses 870,647 rows from 42,695 user-windows
  (users with a positive in their pool, counted once per window), with a 9.1% positive rate.
- An experiment training on full pools (all ~4M rows, earlier pool configuration) did not improve
  validation Recall@10 (0.2253 vs 0.2290 sampled)
  (from development experiments; not saved), so sampling was kept.

## Models compared (fit on A, evaluated on full pools of B, 40,478 users)

| system | Recall@10 | NDCG@10 | MRR@10 |
|---|---|---|---|
| two-stage, HistGradientBoosting | **0.2288** | **0.1924** | 0.2292 |
| two-stage, logistic regression (standardised, median-imputed, no categorical) | 0.2274 | 0.1913 | 0.2289 |
| re-order baseline | 0.2240 | 0.1886 | 0.2239 |
| content (FAISS) baseline | 0.0990 | 0.0738 | 0.0924 |
| popularity baseline | 0.0588 | 0.0374 | 0.0430 |

- **Selection rule:** the highest validation NDCG@10, which picked HGB. In an earlier run, before the
  pool was tuned, logistic regression won by 0.0001
  (from development experiments; not saved). Both models are essentially tied, which shows that
  the signal is dominated by a few history features.
- **HGB parameters:** `max_iter=400, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=50,
  l2_regularization=1.0`, plus scikit-learn's default early stopping on a 10% split, with `cuisine` as
  a native categorical feature.
- **Also tried on validation, not adopted:**
  - within-user rank features: +0.0007 Recall@10, which is noise
    (from development experiments; not saved);
  - separate new-user and warm-user models: no gain.

## New-user strategy

On validation the ranker scored NDCG@10 **0.0325** for users without history, against **0.0346** for
plain local popularity. Every user-history feature is empty for those users. The production strategy
therefore uses popularity for them (`foodrec.coldstart`).

Transparency note: this experiment was run after a first test evaluation had shown the same weakness.
That run is archived in `evaluation/archive/v1_global_ranker_*`. The decision itself used the
validation numbers above, and both variants are reported on test.

## Feature importance (permutation, validation subset of 3,000 users, drop in average precision)

| feature | importance |
|---|---|
| ui_count | 0.104 |
| ui_score | 0.036 |
| src_hist | 0.024 |
| uv_share | 0.016 |
| ui_days_since | 0.014 |
| i_pop_recent | 0.006 |
| cuisine | 0.005 |
| v_pop_all | 0.005 |
| i_repeat_ratio | 0.004 |
| i_pop_area | 0.004 |

Repeat-ordering features dominate. Embedding similarity is not in the top 10.

## Reproducibility

Seeds are fixed (`ranker.seed = 42`, `evaluation.seed = 42`). Popularity ties are broken by catalogue
index. Re-running `./run_pipeline.sh` reproduces the reported numbers up to floating-point noise.
