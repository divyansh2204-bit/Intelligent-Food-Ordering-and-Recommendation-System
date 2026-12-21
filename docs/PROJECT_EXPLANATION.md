# Project explanation and concepts

## What the project does, in one paragraph

A customer opens a food-delivery app. Out of 78,257 recommendable dishes in Stockholm, the system has to
show the ten they are most likely to order next. It does this in two stages. First it cheaply gathers
about 100 plausible candidates:

- dishes the customer ordered before;
- popular dishes at restaurants they used;
- dishes popular in their neighbourhood;
- dishes whose names are semantically close to what they usually order, found with embeddings and FAISS.

Then a trained model scores those 100 using 33 features and shows the top ten, each with a short
reason. Everything is trained and evaluated on real Delivery Hero orders. The app around it lets you
browse, search, fill a cart and place a *simulated* order.

## Concepts

### Content-based recommendation
Recommend items whose *attributes* resemble what the user liked. Here the only content is the product
name and the vendor's cuisine, so "content" means text similarity of names, plus cuisine-share
features. The content baseline (FAISS neighbours of the user vector) reaches Recall@10 0.10. That beats
popularity (0.06) but is far below re-ordering (0.23), because names carry little information about
what someone will order next.

### Collaborative filtering (CF)
Recommend from *behaviour patterns across users*. "People who order X also order Y" is item–item CF.
Learning latent user and item factors from the interaction matrix (matrix factorisation, ALS, BPR) is
model-based CF. This project uses **memory-based collaborative signals** rather than a factor model:

- local popularity, which is co-behaviour of nearby customers;
- item repeat ratio, which is across-user re-order behaviour;
- vendor popularity.

A matrix-factorisation or item-to-item co-occurrence candidate source is the most promising next step,
because 79% of targets are items new to the user. See `IMPLEMENTATION_REPORT.md`. CF cannot help new
items with no interactions; content can.

### Embeddings
A sentence-transformer maps text to a dense vector (384 dimensions here) so that similar meanings end up
close together under cosine similarity. Each item becomes `"name. cuisine"` → vector. A user becomes the
recency- and frequency-weighted mean of the vectors of items they ordered. Two models were compared on
validation candidate recall. The English `all-MiniLM-L6-v2` (0.199) beat the multilingual
`paraphrase-multilingual-MiniLM-L12-v2` (0.148), so it is used.

### FAISS
Facebook AI Similarity Search is a library for fast nearest-neighbour search over vectors. With
L2-normalised vectors, inner product equals cosine similarity, so `IndexFlatIP` gives exact cosine
search. `IndexIVFFlat` clusters the vectors and searches only a few clusters (approximate search),
which matters for millions of items. At 78k items exact search is fast enough, at about 15 s for
40k users (from development experiments; not saved), so the default is flat, and IVF is a config switch.

### Candidate retrieval
The first stage must be *cheap and high-recall*. It only has to get the right items into a pool of
about 100; ordering them is the ranker's job. Its quality is measured by **candidate recall**: here
0.398 of all test targets are in the pool, which is the ceiling for the ranker. Ablations show that the
history and previous-vendor sources add the most. FAISS adds little in this data (0.3936 → 0.3956).

### Ranking
The second stage is *expensive and precise*. It computes rich features for each candidate and orders
them. The ranker here is pointwise: a binary classifier predicts P(ordered | user, item, context), and
candidates are sorted by that probability. Pairwise or listwise learning-to-rank (LambdaMART) optimises
the order more directly, but scikit-learn does not provide it, and on validation the pointwise models
were already close to the re-order ceiling.

### Feature engineering
The features turn raw logs into signals the model can use: counts, recency, shares and ratios computed
**point-in-time** from data before the prediction moment. The most important features are the user's
past count of the item (`ui_count`), its decayed score, whether it came from history, the user's share
of orders at that vendor, and recency. Item and vendor popularity follow.

### Negative sampling
Implicit feedback has positives (orders) but no explicit negatives. Training negatives are sampled from
the *same retrieval pool* the ranker will see at serving time (hard negatives), 10 per positive with a
minimum of 10 per user. Random negatives from the whole catalogue would be too easy: a pizza place 700 km
away is obviously irrelevant. They would also give the model a train/serve mismatch.

### Precision@K
Precision@K is the fraction of the top-K list that is relevant. With about 2.7 targets per user and
K = 10, Precision@10 can be at most about 0.27. The best systems reach 0.060.

### Recall@K
Recall@K is the fraction of the user's relevant items that appear in the top K. It is the headline
metric here: 0.2327 for re-order and 0.2315 for two-stage.

### NDCG@K
Normalised discounted cumulative gain. Each hit earns 1/log2(rank + 1), so higher positions count more,
and the total is divided by the best achievable score. It rewards putting hits near the top.

### MRR
Mean reciprocal rank is the average of 1/rank of the first relevant item (truncated at K here). It
measures "how quickly the user sees something they want". It is the one metric where the two-stage
system is significantly better than re-order (+0.0017).

### Cold-start problems
- **New users** have no history. They get local popularity, or explicit cuisine/price/distance
  preferences plus FAISS from a cuisine preference vector. On this data the learned ranker did not beat
  local popularity for new users.
- **Users with limited history** get the full pipeline, but their history features are thin.
- **New items** have no interactions, so only content retrieval can surface them. On test, the 3.6% of
  targets that were new items got a 0% hit rate.

### Offline evaluation limitations
Logged data reflects what the original app exposed (exposure or selection bias). "Not ordered" is not
"disliked". Offline metrics on 14 days in one city do not guarantee online improvements. Choices tuned
on validation can still overfit that period. A real launch would need an online A/B test measuring
conversion and order value.

## Why the honest result is still useful

In food delivery, "order what you ordered before" is a very strong policy. The data confirms it: 21% of
test targets are exact repeats, and re-order hits 93% of them. The two-stage system does not beat
that policy overall. Its Recall@10 is slightly but significantly lower (0.2315 vs 0.2327), and the NDCG@10
difference is not significant (0.1955 vs 0.1959). On repeat items it is significantly worse (Recall@10
0.908 vs 0.930). It has small, significant gains in MRR@10 (0.2359 vs 0.2342) and in Recall@10 on
new-to-user items (0.0649 vs 0.0610). It also gives the app what a fixed
rule cannot: constraint handling, explanations, preference-based cold start and semantic search. The
evaluation shows exactly where the remaining headroom is, namely retrieval of items new to the user.
