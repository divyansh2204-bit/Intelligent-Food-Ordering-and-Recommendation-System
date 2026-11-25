# Evaluation methodology

Script: `scripts/08_evaluate.py`. Generated outputs:

- `evaluation/EVALUATION_REPORT.md`
- `evaluation/results_summary.csv` (system × segment × metric, with CI and n)
- `evaluation/paired_differences.csv`
- `evaluation/results.json` (ablation and error analysis)

## Protocol

- **Data:** real DHRD Stockholm orders. No synthetic interactions are used anywhere.
- **Split:** the official DHRD split. Profiling shows it is a *global time cut*: every train row is on
  days 0–75, every test row on days 76–89, and no order id crosses the boundary. It is used as is.
- **Prediction point:** the end of day 75. All features, user vectors, popularity tables and baseline
  inputs come from days 0–75 only.
- **Users:** every customer with at least one recommendable item ordered on days 76–89. That is
  **45,359 users** out of 46,264 test customers; the others ordered only add-ons or options.
  - new (0 train orders): 13,018
  - limited (1–2): 12,714
  - established (3+): 19,627
- **Relevant items (targets):** the distinct recommendable products the user ordered on days 76–89.
  That is 122,582 targets, 2.70 per user on average. Relevance is binary.
- **Request context:** the geohash of the user's first test-period order. This is the location an app
  would know at request time. Every system uses the same location and the same 8 km feasibility mask.
- **Same users, same targets, same constraints for every system.** Each system produces a ranked list of
  100 items.

## Systems

| system | definition |
|---|---|
| Popularity (local) | most-ordered feasible items among customers in the request geohash (days 0–75), with global popularity as a tie-break |
| Content (FAISS) | nearest FAISS neighbours of the user vector; popularity fallback for users with no vector |
| Re-order | the user's own past items by frequency × recency, then popular items from their past restaurants, then local popularity |
| Two-stage, ranker for all | retrieval pool (100) ranked by the learned ranker for every user |
| **Two-stage + cold-start** (production) | same, except new users without preferences keep the popularity order (`foodrec.coldstart`) |

The fallbacks make every list exactly 100 items long. Because of them, all baselines coincide for new
users.

## Metrics (`foodrec.metrics`, per user, then averaged over users)

- **Precision@K:** hits in the top K, divided by K.
- **Recall@K:** hits in the top K, divided by the number of relevant items.
- **NDCG@K:** binary gains, DCG = Σ 1/log2(rank + 1) over hits, normalised by the ideal DCG for
  min(|relevant|, K) hits.
- **MRR@K:** 1/rank of the first hit inside the top K, or 0. It is truncated at K.
- **HitRate@K:** 1 if any hit appears in the top K.
- **Candidate Recall@100:** the share of relevant items present among the 100 candidates. For the
  two-stage system this is the retrieval pool; for baselines it is the length-100 list. It is the upper
  bound for the ranker.
- **Repeat / new-to-user recall:** Recall@K computed only over targets the user had (or had not)
  ordered before day 76. Users without any target of that type are excluded from that metric.
- **95% confidence intervals:** percentile bootstrap with 1,000 resamples of users.
- **Paired differences:** the bootstrap of the per-user difference between two systems on the same
  users, which is what decides "significant".
- K = 10 is the headline, and 5, 20 and 100 are also reported.

## Results (test, K = 10)

| system | Precision@10 | Recall@10 | NDCG@10 | MRR@10 | Cand. Recall@100 |
|---|---|---|---|---|---|
| Popularity (local) | 0.0141 | 0.0620 [0.0601, 0.0639] | 0.0396 | 0.0456 | 0.2436 |
| Content (FAISS) | 0.0209 | 0.1016 [0.0992, 0.1040] | 0.0755 | 0.0946 | 0.2171 |
| Re-order | 0.0601 | **0.2327** [0.2291, 0.2364] | **0.1959** | 0.2342 | 0.3703 |
| Two-stage, ranker for all | 0.0598 | 0.2298 [0.2264, 0.2333] | 0.1948 | 0.2356 | 0.3982 |
| Two-stage + cold-start | 0.0600 | 0.2315 [0.2279, 0.2350] | 0.1955 | **0.2359** | **0.3982** |

### By segment (Recall@10 / NDCG@10)

| system | new (13,018) | limited (12,714) | established (19,627) |
|---|---|---|---|
| Popularity | 0.0612 / 0.0360 | 0.0607 / 0.0373 | 0.0634 / 0.0435 |
| Content | 0.0612 / 0.0360 (fallback) | 0.1140 / 0.0857 | 0.1203 / 0.0950 |
| Re-order | 0.0612 / 0.0360 (fallback) | **0.2285** / **0.1916** | **0.3492** / 0.3048 (tie) |
| Two-stage + cold-start | 0.0612 / 0.0360 (popularity) | 0.2281 / 0.1903 | 0.3466 / 0.3048 (tie) |

The full tables with CIs, including the ranker-for-all variant, are in `evaluation/EVALUATION_REPORT.md`.

### Two-stage + cold-start minus re-order (paired, 95% CI)

| segment | Recall@10 | NDCG@10 | MRR@10 |
|---|---|---|---|
| all | −0.0013 [−0.0025, −0.0001] | −0.0004 [−0.0013, +0.0005] | **+0.0017** [+0.0002, +0.0031] |
| limited | −0.0005 (n.s.) | −0.0013 (n.s.) | +0.0010 (n.s.) |
| established | −0.0026 [−0.0047, −0.0006] | −0.0000 (n.s.) | **+0.0033** [+0.0004, +0.0061] |

**Repeat vs new-to-user targets (all users):**

| metric | two-stage + cold-start | re-order | difference |
|---|---|---|---|
| Recall@10, repeat targets (14,051 users) | 0.9082 | 0.9300 | −0.0218, significant |
| Recall@10, new-to-user targets (40,290 users) | 0.0649 | 0.0610 | +0.0038, significant |

**Conclusion.** The two-stage system **does not beat** the re-order baseline on Recall@10, and it ties on
NDCG@10. It is slightly better at putting a relevant item first (MRR) and at surfacing items new to the
user. It is worse at exact re-orders. Its retrieval pool covers more targets (0.398 vs 0.370), but the
extra coverage is mostly new-to-user items that the ranker rarely lifts into the top 10. For new users,
the production system *is* local popularity by design. The ranker-for-all variant is significantly worse
for them (−0.0057 Recall@10).

## Error analysis (two-stage + cold-start, K = 10)

- **Where targets end up:** of 122,582 target items, 22.2% are hit in the top 10, 16.6% are retrieved
  but ranked below 10, and **61.2% are never retrieved**. Only 1.4% of targets are missed because their
  vendor is outside the 8 km radius.
- **Repeat vs new:** 21.0% of targets are repeats, with an 87.7% hit rate. 79.0% are new to the user,
  with a 4.8% hit rate.
- **New items:** 3.6% of targets have no prior orders at all, with a **0.0%** hit rate. Name-only
  content is too weak for new-item cold start in this data.
- **Users with zero hits:** 64.9% overall (new 90.4%, limited 69.5%, established 44.9%).
- **Versus re-order:** the two-stage system hits where re-order misses for 1.73% of users, and the
  reverse happens for 1.60%. The two lists are nearly the same for most users.
- **Recall@10 by number of targets:** 0.241 for 1, 0.231 for 2–3, 0.224 for 4–6, 0.198 for 7+.
- **By cuisine:** hit rates are similar across the large cuisines, between 0.19 and 0.25 (table in the
  report).

**What would move the numbers:** better *new-to-user* retrieval, which is 79% of targets. Options
include collaborative signals (item-to-item co-occurrence, matrix factorisation), session and basket
context (what goes with what), and time-of-day or day-of-week features. These are listed in
`IMPLEMENTATION_REPORT.md`.

## Offline evaluation limitations

- **Implicit feedback with exposure bias.** Customers could only order what Delivery Hero's own app
  showed them. An unordered item is not necessarily irrelevant.
- **Narrow window.** The test covers 14 days in one city. Seasonality, menu changes and other markets
  are not represented.
- **Offline is not online.** Offline gains do not guarantee online gains, and the ranking changes what
  users see. An A/B test would be required.
- **Partly validation-driven design.** The pool composition, ranker and new-user strategy were tuned on
  validation. One test run happened before the new-user change (archived), so the test set is not
  perfectly untouched. Both variants are reported.
- **Targets exclude options and add-ons** by rule, and the rule is imperfect (priced toppings remain).
- **CIs reflect user sampling only,** not model-training randomness.
