# CLAUDE CODE TASK: BUILD A COMPLETE INTELLIGENT FOOD ORDERING AND RECOMMENDATION SYSTEM

You are an autonomous senior machine learning engineer, recommendation systems specialist, backend developer, and full-stack application engineer.

Build a complete, GitHub-ready intelligent food recommendation and simulated ordering application from scratch.

**Project name:** Intelligent Food Ordering and Recommendation System

**Repository folder:** `intelligent-food-recommendation-system`

Work inside the current VS Code workspace.

Do not stop after creating a recommendation notebook or a simple menu interface.

Build the complete application, recommendation pipeline, database, model evaluation, simulated ordering functionality, tests, and documentation.

## 1. Project objective

Develop a food ordering application with a genuine two-stage recommendation system.

The recommendation architecture must contain:

**Stage 1: Candidate retrieval** — Use embeddings and FAISS to identify a relevant subset of menu items.

**Stage 2: Candidate ranking** — Use a trained machine learning model to rank candidates according to predicted user relevance.

The project must demonstrate actual machine learning and ranking evaluation rather than only hard-coded recommendations.

## 2. Technology stack

Use:

- Python
- Pandas
- NumPy
- scikit-learn
- Sentence Transformers
- FAISS
- SQLite
- SQLAlchemy
- Streamlit
- Plotly
- Pytest

Use FastAPI only if separating backend and frontend services provides a clear benefit.

Prefer free/open-source models.

Do not require paid APIs.

## 3. Dataset

Find a suitable publicly available food recommendation or food ordering dataset.

Prefer a dataset containing:

- Menu items
- Restaurants
- Cuisine types
- Item descriptions
- Prices
- User interactions
- Ratings or orders
- Interaction timestamps

Verify the dataset's licence and actual available fields.

If a complete real-world dataset is unavailable, combine a verified public food catalogue with clearly labelled synthetic user interactions.

Do not present synthetic interactions as real customer behaviour.

Create enough demonstration data to test candidate retrieval, ranking, and cold-start functionality.

## 4. Database architecture

Create appropriate tables:

- `users`
- `restaurants`
- `menu_items`
- `user_interactions`
- `orders`
- `order_items`

Add other tables only where justified.

Use primary keys, foreign keys, and constraints.

The ordering system is a simulation.

Do not implement real payment processing.

## 5. Recommendation architecture

Implement:

User preferences/history → User representation → Candidate retrieval → FAISS → Ranking model → Top-K recommendations → Explanation → User interface.

Keep retrieval and ranking as separate reusable modules.

## 6. Baseline recommenders

Implement at least two baselines:

1. Popularity-based recommendations.
2. Content similarity-based recommendations.

Evaluate these before comparing them with the complete two-stage system.

## 7. Candidate retrieval

Use Sentence Transformers to generate embeddings from menu-item descriptions and relevant metadata.

Build a FAISS index.

Construct user representations using available preferences or interaction history.

Retrieve a configurable candidate pool, initially around 100 items where catalogue size permits.

Support filtering for explicit constraints such as selected dietary preferences and availability when these attributes exist.

Do not infer sensitive user preferences from unsupported data.

## 8. Ranking model

Train a scikit-learn model to rank retrieved candidates.

Potential features:

- User-item embedding similarity
- Cuisine preference match
- Historical interaction strength
- Item popularity
- Price preference match
- Item metadata
- Restaurant metadata

Use a clearly defined training label.

Explain negative sampling.

Prevent data leakage.

Avoid using future interactions to generate training-time popularity features.

Use a chronological split when reliable timestamps exist.

## 9. Recommendation evaluation

Implement:

- Precision@K
- Recall@K
- NDCG@K
- MRR
- Candidate Recall@K

Evaluate the following systems:

1. Popularity baseline
2. Content-based baseline
3. Two-stage retrieval and ranking

Use the same held-out evaluation data for fair comparisons.

Report actual results and error analysis.

Do not fabricate improvements.

If the interaction data is synthetic, explicitly explain that offline metrics may not generalise to real customer behaviour.

## 10. Cold-start handling

Implement separate recommendation strategies for:

- New users
- Users with limited history
- New menu items
- Users with established interaction history

Use explicit preferences, content features, and popularity where appropriate.

## 11. Recommendation explanations

Display short explanations grounded in actual model features.

Examples:

- Matches your selected cuisine preference.
- Similar to items you previously selected.
- Matches your requested dietary category.

Do not generate explanations that imply user history that does not exist.

## 12. Simulated food ordering application

Create a Streamlit application with:

- **Home:** Featured items and personalised recommendations.
- **Restaurant browser:** Restaurant and menu exploration.
- **Search:** Search by item name, cuisine, and available attributes.
- **Recommendations:** Ranked personalised suggestions.
- **Cart:** Add, remove, and update quantities.
- **Checkout simulation:** Create a simulated order without real payments.
- **Order history:** View previous simulated orders.
- **Preferences:** Set cuisine and other supported preferences.
- **Model insights:** Display recommendation methodology and evaluation results.

Use a clean, consistent interface.

## 13. Data and model pipeline

Implement scripts for:

- Dataset ingestion
- Data validation
- Feature engineering
- Embedding generation
- FAISS index creation
- Ranking model training
- Model evaluation
- Saving and loading model artifacts

Keep training separate from application inference.

Do not retrain the entire model on every Streamlit page refresh.

## 14. Testing

Create tests for:

- Database operations
- Menu retrieval
- Candidate retrieval
- Ranking features
- Model inference
- Evaluation metrics
- Cold-start behaviour
- Cart calculations
- Order simulation
- Recommendation constraints
- Data leakage checks

Include integration tests for the recommendation pipeline.

## 15. Repository structure

Create:

- `src/`
- `data/`
- `models/`
- `scripts/`
- `evaluation/`
- `tests/`
- `configs/`
- `docs/`
- `app.py`
- `README.md`
- Dependency files
- `.gitignore`

Do not commit unnecessary large embedding indexes or model weights.

Provide scripts to regenerate them.

## 16. Documentation

Create:

- `docs/ARCHITECTURE.md`
- `docs/DATABASE_DESIGN.md`
- `docs/RECOMMENDATION_PIPELINE.md`
- `docs/MODEL_TRAINING.md`
- `docs/EVALUATION_METHODOLOGY.md`
- `docs/PROJECT_EXPLANATION.md`
- `docs/INTERVIEW_PREPARATION.md`
- `docs/IMPLEMENTATION_REPORT.md`

Explain: content-based recommendation, collaborative filtering, embeddings, FAISS, candidate retrieval, ranking, feature engineering, negative sampling, Precision@K, Recall@K, NDCG, MRR, cold-start problems, and offline evaluation limitations.

Include at least 25 technical interview questions with answers grounded in the implemented system.

## 17. Completion criteria

The project must include a working application, database, candidate retrieval system, trained ranking model, baseline comparisons, offline evaluation, and simulated ordering workflow.

Run the training and evaluation pipelines where resources permit.

Run automated tests and fix errors.

If real interaction data is unavailable, use a clearly labelled synthetic dataset and explain the limitations.

Provide exact commands to install dependencies, prepare data, train the model, evaluate recommendations, and launch the application.

Finish all feasible implementation work autonomously.

Begin implementation immediately. Do not respond with only a plan.

## 18. Environment, data and design specifics (added by project owner)

This section overrides any conflicting instruction in sections 1–17.

### Environment
- macOS (Apple Silicon, 16 GB RAM). Create the virtual environment in `.venv`
  with Python 3.12 (`python3.12 -m venv .venv`), NOT the system default Python 3.15.
- Use SQLite only. Do NOT use, create, or modify anything in PostgreSQL. No LLM is
  needed; do not use Ollama. Public Hugging Face model downloads are allowed.
  Use Apple MPS if available, otherwise CPU; use `faiss-cpu`.
- The workspace already contains `docs/spec.md` and `data/raw/`. Do not delete or
  modify these. Build the project around them.

### Dataset: Delivery Hero Recommendation Dataset (DHRD), Stockholm — REAL data
- Source: Delivery Hero (Assylbekov, Bali, Bovard, Klaue), "Delivery Hero
  Recommendation Dataset: A Novel Dataset for Benchmarking Recommendation
  Algorithms", ACM RecSys 2023; github.com/deliveryhero/dh-reco-dataset; MIT licence.
  Cite it in the README and docs. Downloaded manually — do NOT download anything.
- Files in `data/raw/data_se/` (plus `data/raw/readme.md`, the dataset's own readme):
  - `orders_se.txt` (756,738 rows), `orders_se_train.txt` (617,196),
    `orders_se_test.txt` (139,542). Columns: (unnamed index), customer_id, geohash,
    order_id, vendor_id, product_id, day_of_week, order_time, order_day.
    One row per ordered product.
  - `products_se.txt` (111,046 rows). Columns: (unnamed index), vendor_id,
    product_id, name, unit_price.
  - `vendors_se.txt` (1,148 rows). Columns: (unnamed index), vendor_id, chain_id,
    geohash, primary_cuisine.
- The interactions are REAL customer orders: do NOT generate synthetic users or
  interactions for training or evaluation. Orders a person places in the Streamlit
  app are a separate simulation: store them flagged as simulated and never mix them
  into training or evaluation data. Demo users in the app are real anonymised
  customer_ids from the data.
- Known properties to verify and handle (profile everything first and report):
  - `order_day` is a RELATIVE day index such as "11 days", not a calendar date;
    build ordering from order_day + order_time. Never invent calendar dates.
  - `unit_price` is a scaled/normalised value (e.g. 0.496), not a real currency.
    Present it only as "relative price"; never show SEK or any currency.
  - Product names are multilingual (e.g. Spanish) and include generic option
    names such as "Small" (sizes/add-ons). Detect and report such items; decide and
    document how they are handled in retrieval and recommendations.
  - Check whether product_id is unique on its own or only within vendor_id, and
    whether every ordered product and vendor exists in products/vendors.
  - Cuisine exists only at vendor level (primary_cuisine); chain_id is often empty.
  - There are no ratings, item descriptions, or dietary attributes: this is
    implicit feedback; item text = product name + vendor cuisine (+ chain if
    useful). Dietary filtering is NOT supported — say so; never infer diet from names.
  - Geohash is available for customers and vendors: you may use distance between
    customer and vendor geohash as a feasibility constraint and/or ranking feature.
- Profile the official train/test split: determine exactly how it was made (by time,
  per customer, etc.), check for leakage and customer/item overlap, and document it.
  Use it as the held-out test set; build validation from train chronologically.
  Compute popularity and history features only from data available before the
  prediction point.

### Modelling and evaluation rules
- Repeat ordering is very common in food delivery. Add a strong "re-order"
  baseline (the customer's own previously ordered items/vendors, ranked by
  frequency and recency) alongside popularity and content baselines. Report
  honestly whether the two-stage model beats it, overall and for each user segment
  (new / limited history / established), and for repeat vs new-item targets.
- Embeddings: compare `sentence-transformers/all-MiniLM-L6-v2` with a multilingual
  model (e.g. `paraphrase-multilingual-MiniLM-L12-v2`) on validation candidate
  recall, and choose by that; document the choice.
- Decide and document the recommendation target (menu items, possibly restricted
  to feasible vendors) and the definition of a relevant item for evaluation.
- All baselines and the two-stage system must be evaluated on exactly the same
  held-out users and targets. Report sample sizes and, where feasible, confidence
  intervals (e.g. bootstrap over users).
- Never describe anything you wrote as "hand-written", "manually verified", or
  "human-reviewed".

### Workflow rules
- Initialise git at the start. Commit after each completed phase with a clear
  message. At the end, create a NEW PRIVATE GitHub repo named
  `two-stage-food-recommender` with `gh` and push to it.
- NEVER push to, modify, or delete any existing GitHub repository. NEVER use
  `git push --force` or `--force-with-lease`. If the repo name is already taken
  or any push fails, stop, record it in PROGRESS.md, and leave the push to me.
- Never commit `data/raw/`, processed data dumps, embeddings, FAISS indexes, model
  files, SQLite database files, `.env`, or `.venv/`. Before pushing, run
  `git ls-files | grep -Ei 'data/raw|\.faiss$|\.npy$|\.index$|\.pkl$|\.joblib$|\.db$|\.sqlite|(^|/)\.env$|\.venv'`
  and push only if it prints nothing.
- Maintain `PROGRESS.md`: after each phase, record what is done and what is next,
  so a new session can resume if this one stops.
- Screenshots are optional. If capturing them needs system permissions, skip them.