#!/usr/bin/env bash
# Rebuild everything from data/raw/data_se (DHRD Stockholm). ~10 minutes on an Apple Silicon laptop.
set -euo pipefail
PY=${PY:-.venv/bin/python}
$PY scripts/01_ingest_and_validate.py      # ingest + validate -> data/processed/*.parquet
$PY scripts/02_profile_data.py             # evaluation/data_profile.md
$PY scripts/03_build_database.py           # data/app.db (SQLite)
$PY scripts/04_build_embeddings.py         # models/embeddings/*.npy (both candidate models)
$PY scripts/05_select_embedding_model.py   # validation candidate recall -> models/selected_embedding.txt
$PY scripts/06_build_faiss_index.py        # models/faiss_<model>.index
$PY scripts/07_train_ranker.py             # models/ranker.joblib + evaluation/ranker_validation.json
$PY scripts/08_evaluate.py                 # official test period -> evaluation/EVALUATION_REPORT.md
$PY scripts/09_build_serving_artifacts.py  # models/serving/* for the app
echo "Done. Launch the app with: .venv/bin/streamlit run app.py"
