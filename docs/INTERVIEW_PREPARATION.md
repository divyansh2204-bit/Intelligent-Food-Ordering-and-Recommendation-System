# Interview preparation

Thirty technical questions, with answers based on what this repository actually implements and
measures.

### Data

**1. What data did you use, and is it real?**
The Delivery Hero Recommendation Dataset (RecSys 2023, MIT licence), Stockholm subset: 756,738 order
rows, 400,000 orders, 122,931 customers, 1,148 vendors and 111,046 products. The interactions are real
anonymised customer orders. No synthetic users or interactions were generated. App orders are
simulated and stored separately.

**2. How was the official train/test split made?**
I profiled it instead of assuming. It is a global time cut: train is days 0–75, test is days 76–89, and
the indices partition the full file with no shared order ids. 71.1% of test customers appear in train
and 28.9% are new. 3.5% of test rows are products never ordered in train.

**3. What were the data-quality surprises?**
- `order_day` is a relative index, not a date.
- `unit_price` is scaled to [0, 1].
- 27% of products have price 0 (add-ons), and generic options such as *Standard* or *12 bitar* exist.
- Duplicate rows inside an order encode quantity.
- Names are multilingual.
- A tiny tail of customer geohashes sits about 740 km away.

`product_id` turned out to be globally unique, and there are no referential gaps.

**4. How do you handle add-ons and options?**
Rules in `classify_item`: price 0 → add-on; the whole name is a size or variant word → generic option;
a short *Extra/Utan/Med …* name → modifier. Only real items are recommendable or used as targets, which
keeps 96.7% of ordered units. Priced toppings such as *Bacon* cannot be separated reliably, so they
stay in, and that is documented.

**5. Why no dietary filtering?**
The data has no dietary attributes, and inferring diet from names would be unreliable and potentially
sensitive. The app says explicitly that it is unsupported.

### Architecture

**6. Why two stages?**
Scoring 78k items with a rich model for every request is wasteful. Retrieval cheaply narrows to 100
high-recall candidates. The ranker spends compute on those 100 with 33 features. The stages can also be
measured separately: candidate recall 0.398, and how much of that ceiling the ranker converts.

**7. What goes into the candidate pool?**
- the user's past items (cap 40);
- popular items from their past vendors (cap 30);
- local geohash popularity (cap 20);
- FAISS neighbours (cap 10, with the top-300 semantic neighbourhood ordered by local popularity);
- a popularity top-up to 100.

All of it is restricted to an 8 km delivery radius and other explicit constraints.

**8. How did you choose the pool composition?**
On validation candidate recall, never on test:

- adding the previous-vendor source raised recall from 0.255 to 0.299
  (from development experiments; not saved);
- geohash popularity doubled new-user recall (0.110 → 0.232)
  (from development experiments; not saved);
- uncapped similarity-ordered FAISS *hurt* (0.353 vs 0.383)
  (from development experiments; not saved), so it was capped and re-ordered.

**9. How is a user represented?**
As a weighted mean of the embeddings of the items they ordered, with weight
Σ exp(−ln2 · age/30 days) (frequency × recency), L2-normalised. New users with cuisine preferences get
the mean of cuisine centroid vectors.

**10. Which embedding model, and why?**
I compared `all-MiniLM-L6-v2` with `paraphrase-multilingual-MiniLM-L12-v2` on validation FAISS-only
candidate recall@100. The English model won 0.199 to 0.148, even though the names are mostly Swedish.
Many ordered names are international tokens (*Pad Thai*, *Margherita*), and lexical closeness matters.
It is also about 5× faster (from development experiments; not saved).

**11. Which FAISS index, and why?**
`IndexFlatIP` on normalised vectors, i.e. exact cosine search. At 78k × 384 it searches 40k users in
about 15 s (from development experiments; not saved). IVF is available through config for larger catalogues. Feasibility filtering is done after
the search over 600 raw neighbours.

### Ranking

**12. What is the label?**
1 if the candidate is among the distinct recommendable items the user ordered in the 14-day target
window right after the history cut; otherwise 0.

**13. Explain your negative sampling.**
Negatives are candidates from the same user's retrieval pool that were not ordered. They are hard
negatives that match the serving distribution. I keep all positives plus max(10, 10 × positives)
sampled negatives. Users without a positive in the pool are dropped from training. The result is a
9.1% positive rate over 870k rows. Training on full pools did not help on validation.

**14. How do you prevent leakage?**
- Every feature comes from a `History(history_end)` that only sees rows with `day ≤ history_end`.
  Popularity is recomputed per window.
- Training windows (0–47 → 48–61, 0–61 → 62–75) lie entirely inside the official train period.
- `build_eval_set` asserts that the history ends before the targets start.
- A unit test appends fake future orders and checks that all features are unchanged.
- An integration test checks that the saved ranker's windows end before the test period.

**15. Which model did you pick, and how?**
HistGradientBoostingClassifier versus logistic regression, fit on window A and evaluated on window B by
NDCG@10. HGB scored 0.1924 and LR 0.1913, essentially tied. The final model is refit on A + B. The tie
tells you the signal is concentrated in a few history features.

**16. What are the most important features?**
By permutation importance (drop in average precision): `ui_count` 0.104, `ui_score` 0.036, `src_hist`
0.024, `uv_share` 0.016, `ui_days_since` 0.014, then popularity features. Embedding similarity is not in
the top 10.

**17. Why pointwise rather than LambdaMART?**
scikit-learn has no listwise learner, and the spec asked for scikit-learn. Validation results were
already within about 0.005 of the re-order ceiling for warm users, and most misses are retrieval
misses (61% of targets are never retrieved), so a better loss would not fix the main bottleneck.

### Evaluation

**18. Define your evaluation target.**
For each of the 45,359 test customers with at least one recommendable order on days 76–89, the relevant
set is the distinct recommendable products they ordered in those days. The prediction is made at the
end of day 75. The request location is the geohash of their first test order.

**19. Which metrics, and why?**
Precision, Recall, NDCG and MRR at K = 10, plus 5, 20 and 100. Candidate Recall@100 measures the
retrieval ceiling. Recall is split into repeat and new-to-user targets, because re-ordering dominates
food delivery.

**20. How do you know differences are real?**
I use a bootstrap over users (1,000 resamples) for the CIs and a paired bootstrap of per-user
differences on identical users. For example, two-stage minus re-order on Recall@10 is −0.0013
[−0.0025, −0.0001], which is significant but tiny.

**21. Does your model beat the baselines?**
- Yes against popularity and content, by a large margin.
- Against re-order: no on Recall@10 (−0.0013), a tie on NDCG@10, and a small win on MRR@10 (+0.0017).
- It wins on new-to-user items (+0.0038) and loses on exact repeats (−0.0218).
- For established users: MRR +0.0033, Recall −0.0026. For limited users there is no significant
  difference.

**22. What does the error analysis say?**
Of the targets, 22.2% are hit in the top 10, 16.6% are retrieved but ranked lower, and 61.2% are never
retrieved (only 1.4% because of the radius). 79% of targets are new to the user, with a 4.8% hit rate.
New items (3.6% of targets) are never hit. 90% of new users get zero hits.

**23. What are the limits of offline evaluation here?**
- Exposure bias: users only ordered what the original app showed them.
- Implicit feedback: unordered does not mean irrelevant.
- One city and 14 days.
- One test run happened before the new-user strategy change. It is archived and disclosed.

An online A/B test would be needed before claiming business impact.

### Cold start and product

**24. How do you handle a brand-new user?**
- Without preferences: local popularity, i.e. what customers in their geohash order. This matched or
  beat the learned ranker on validation (NDCG@10 0.0346 vs 0.0325).
- With cuisine/price/distance preferences: hard filters, plus FAISS from a cuisine centroid vector, plus
  the ranker. The explanations never claim a history.

**25. And limited-history users?**
The full pool and the ranker. Their few past items and vendors still help a lot: two-stage Recall@10 is
0.228 for limited users versus 0.061 for popularity.

**26. And new menu items?**
They have zero interactions, so only content retrieval (FAISS) or the "New on the menu" list can surface
them. Offline they were never hit in the top 10. Name-only embeddings are not enough, and richer item
content (descriptions, images) would be needed.

**27. How are explanations generated, and how do you keep them honest?**
`explain()` maps actual feature values to sentences: `ui_count > 0` → "You ordered this N times";
`uv_count` → "From a restaurant you ordered from"; preference match; `emb_sim > 0.5` with the nearest
real past item → "Similar to …"; local popularity; distance. History-based reasons require
`u_n_orders > 0`, and a unit test checks that nothing implies history for a new user.

**28. How is the simulated ordering kept away from training data?**
- The ML pipeline reads only parquet files built from raw DHRD files.
- App orders go to `orders`/`order_items` with a CHECK `is_simulated = 1`.
- `user_interactions` has a CHECK `source = 'dhrd'`.
- An integration test places simulated orders and confirms that recommendations are unchanged.

**29. How does the app avoid retraining?**
`scripts/09_build_serving_artifacts.py` saves the catalogue, the point-in-time history over all real
data, cuisine centroids and demo users. The app loads them with `st.cache_resource` in about 1–2 s, and
a request takes about 30–50 ms (from development experiments; not saved).

**30. What would you do next?**
1. Add a collaborative candidate source: item-to-item co-occurrence or implicit matrix factorisation
   (ALS or BPR) to target new-to-user items.
2. Add basket and context features: hour of day, day of week, what is already in the cart.
3. Try LightGBM's LambdaRank if a non-sklearn dependency is acceptable.
4. Add per-vendor diversity in the top K.
5. Evaluate per-order (next-basket) rather than per 14-day window.
6. Run an online A/B test.
