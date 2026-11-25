# models/

Generated artifacts. Nothing here except this file is committed; regenerate with `./run_pipeline.sh`.

| file | produced by | content |
|---|---|---|
| `embeddings/<model>.npy`, `.ids.txt` | `scripts/04_build_embeddings.py` | L2-normalised item embeddings (name + cuisine) and their product_id order |
| `selected_embedding.txt` | `scripts/05_select_embedding_model.py` | model chosen by validation candidate recall |
| `faiss_<model>.index` | `scripts/06_build_faiss_index.py` | FAISS inner-product index over recommendable items |
| `ranker.joblib` | `scripts/07_train_ranker.py` | scikit-learn ranker + feature list + training metadata |
| `serving/catalog_history.joblib` | `scripts/09_build_serving_artifacts.py` | catalogue + point-in-time history over all real data (days 0–89) |
| `serving/cuisine_centroids.npy` | same | preference vectors per cuisine (new users with explicit preferences) |
| `serving/demo_users.json` | same | real anonymised customer_ids per segment + one app-only guest profile |
