# Intelligent Food Ordering and Recommendation System

A food recommendation and simulated ordering application built with Streamlit. A two-stage pipeline retrieves candidate items with history, popularity and FAISS similarity search, then ranks them with a trained scikit-learn model.

## Live demo

**[Open the live app](https://intelligent-food-ordering-and-recommendation-system.streamlit.app/)**:
browse restaurants, order as one of 30 demo customers (real DHRD Stockholm order histories,
relabelled) or as a new customer, and get live two-stage recommendations with explanations,
semantic search and the offline evaluation. Source: branch `streamlit-cloud-demo` (see
`deploy/README.md`).

Training and offline evaluation use **real food-delivery orders** from the Stockholm subset of the Delivery Hero Recommendation Dataset.

- **Stage 1, retrieval:** a candidate pool of 100 items per request. It combines the user's past items,
  popular items from restaurants they used before, local popularity, and Sentence-Transformer/FAISS
  neighbours. Everything is restricted to restaurants within a delivery radius.
- **Stage 2, ranking:** a `HistGradientBoostingClassifier` that scores each candidate with 33
  point-in-time features. It is trained with hard negatives sampled from the retrieval pool.
- **Cold start:** explicit strategies for new users (local popularity, or explicit preferences),
  limited-history users, established users, and new menu items.
- **Evaluation:** Precision/Recall/NDCG/MRR@K and Candidate Recall@100 on the official DHRD time-based
  test split. Results are broken down by user segment and by repeat vs new-to-user targets, with
  bootstrap confidence intervals.
- **App:** home, restaurant browser, keyword and semantic search, recommendations with explanations,
  cart, simulated checkout, order history, preferences, and model insights.

## Results (official test period, 45,359 users, real orders)

| system | Recall@10 | NDCG@10 | MRR@10 | Candidate Recall@100 |
|---|---|---|---|---|
| Popularity (local) | 0.0620 | 0.0396 | 0.0456 | 0.2436 |
| Content (FAISS) | 0.1016 | 0.0755 | 0.0946 | 0.2171 |
| **Re-order baseline** | **0.2327** | **0.1959** | 0.2342 | 0.3703 |
| Two-stage + cold-start strategy | 0.2315 | 0.1955 | **0.2359** | **0.3982** |

**Results interpretation:** the two-stage system **does not beat** the re-order baseline on Recall@10, which
re-recommends the customer's own past items:

- **Recall@10:** paired difference −0.0013, 95% CI [−0.0025, −0.0001].
- **NDCG@10:** statistically tied.
- **MRR@10:** slightly better (+0.0017, CI [+0.0002, +0.0031]).
- **Items new to the user:** better (+0.0038).
- **Exact re-orders:** worse (−0.0218).
- **Candidate recall:** clearly higher (0.398 vs 0.370).

For new users it equals local popularity by design. Full tables, CIs, segments and error analysis are in
[evaluation/EVALUATION_REPORT.md](evaluation/EVALUATION_REPORT.md). These are offline results for one
city over a 14-day test window; see the limitations below.

## Dataset

**Delivery Hero Recommendation Dataset (DHRD)**, Stockholm subset. Citation: Yernat Assylbekov, Raghav
Bali, Luke Bovard, Christian Klaue, *"Delivery Hero Recommendation Dataset: A Novel Dataset for
Benchmarking Recommendation Algorithms"*, ACM RecSys 2023. Source:
[github.com/deliveryhero/dh-reco-dataset](https://github.com/deliveryhero/dh-reco-dataset). Licence: MIT.

The raw files are **not** included in this repository. Place them in `data/raw/data_se/` (the
`orders_se*.txt`, `products_se.txt` and `vendors_se.txt` files).

What the data does and does not contain (all checked in
[evaluation/data_profile.md](evaluation/data_profile.md)):

- **Orders:** 756,738 order rows, 400,000 orders, 122,931 customers, 1,148 vendors, 111,046 products.
  These are real customer orders, with no synthetic users or interactions.
- **Time:** `order_day` is a relative day index (0–89), not a date. Ordering uses day + `order_time`.
- **Price:** `unit_price` is scaled to [0, 1] and is shown only as *relative price*. It is never a
  currency.
- **Official split:** a global time cut. Train is days 0–75 and test is days 76–89. 13,387 of the 46,264
  test customers are new.
- **Text:** there are no descriptions, ratings or dietary attributes. Item text is the product name plus
  the vendor cuisine. **Dietary filtering is not supported.**
- **Add-ons and options:** 27% of catalogue products have price 0 (add-ons), and names such as
  *Standard / Stor / 12 bitar* are size or option entries. Both are detected and excluded from
  recommendations and targets.

## Quick start

Requires macOS or Linux and Python 3.12. The first run downloads two public Hugging Face models
(about 0.6 GB).

```bash
git clone https://github.com/divyansh2204-bit/Intelligent-Food-Ordering-and-Recommendation-System.git
cd Intelligent-Food-Ordering-and-Recommendation-System
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

# put the DHRD Stockholm files in data/raw/data_se/, then run the whole pipeline (~10 min on Apple Silicon):

./run_pipeline.sh

# or step by step:

.venv/bin/python scripts/01_ingest_and_validate.py     # prepare data: ingest + validate
.venv/bin/python scripts/02_profile_data.py            # data profile report
.venv/bin/python scripts/03_build_database.py          # SQLite database
.venv/bin/python scripts/04_build_embeddings.py        # embeddings (both candidate models)
.venv/bin/python scripts/05_select_embedding_model.py  # pick the model on validation
.venv/bin/python scripts/06_build_faiss_index.py       # FAISS index
.venv/bin/python scripts/07_train_ranker.py            # train the ranker
.venv/bin/python scripts/08_evaluate.py                # evaluate recommendations on the test period
.venv/bin/python scripts/09_build_serving_artifacts.py # artifacts for the app

.venv/bin/python -m pytest                             # 43 tests (integration tests skip if artifacts are missing)
.venv/bin/streamlit run app.py                         # launch the app
```

## Repository layout

```
app.py                  Streamlit app (inference only)
src/foodrec/            package: data, db, history, embeddings, retrieval, features, ranking,
                        baselines, coldstart, explain, metrics, evaluation, recommender, cart, pipeline
scripts/01..09_*.py     pipeline steps
configs/config.yaml     all parameters (windows, pool sizes, radius, model settings)
evaluation/             generated reports (data profile/validation, embedding selection, ranker
                        validation, test results; archive/ holds the first test run)
tests/                  pytest unit + integration tests
docs/                   architecture, database, pipeline, training, evaluation and explanations
data/, models/          generated, git-ignored
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Database design](docs/DATABASE_DESIGN.md)
- [Recommendation pipeline](docs/RECOMMENDATION_PIPELINE.md)
- [Model training](docs/MODEL_TRAINING.md)
- [Evaluation methodology](docs/EVALUATION_METHODOLOGY.md)
- [Project explanation](docs/PROJECT_EXPLANATION.md), which covers the concepts
- [Implementation report](docs/IMPLEMENTATION_REPORT.md)

## Limitations

- **Offline evaluation on implicit feedback.** "Not ordered" does not mean "not relevant", and the logs
  carry the exposure bias of Delivery Hero's own app. Offline gains may not translate into online
  results.
- **Narrow scope.** The data covers one city and 90 relative days. Restaurants have no names, so they are
  shown by anonymised id and cuisine.
- **Weak item text.** Names only, in several languages. Content similarity therefore adds little beyond
  popularity and history signals: removing FAISS from the pool lowers candidate recall only from 0.3956
  to 0.3936.
- **Simulation only.** Orders placed in the app are stored with `is_simulated = 1`, involve no payment,
  and are never used for training or evaluation.
