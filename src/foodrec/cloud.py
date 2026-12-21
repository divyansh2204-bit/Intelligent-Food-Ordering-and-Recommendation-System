"""Cloud demo mode (FOODREC_CLOUD_DEMO=1): load everything from deploy/bundle/.

Same model, features, candidate sources and ranking code as local mode. Only storage differs:
- item vectors are float32, stored as byte ranges of the original .npy and checked by SHA-256;
- the FAISS IndexFlatIP is rebuilt from them, and the recommender reads the vectors from the
  index's own memory, so one copy is kept;
- 30 relabelled customers keep their history, everyone else exists only as item/vendor/area totals;
- each visitor gets a private in-memory copy of the small SQLite database.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import sqlite3
from pathlib import Path

import faiss
import joblib
import numpy as np
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from .config import REPO_ROOT, Config, load_config
from .embeddings import slug
from .pipeline import selected_embedding
from .ranking import Ranker
from .recommender import Recommender, serving_dir

BUNDLE = REPO_ROOT / "deploy" / "bundle"


def enabled() -> bool:
    return os.environ.get("FOODREC_CLOUD_DEMO", "1") != "0"


def cloud_config(bundle: Path = BUNDLE) -> Config:
    """The normal config with its paths pointed at the bundle; every other setting is unchanged."""
    raw = copy.deepcopy(load_config().raw)
    raw["paths"].update(models_dir=str(bundle), eval_dir=str(bundle / "evaluation"),
                        db_path=str(bundle / "app_demo.db"))
    return Config(raw)


# ------------------------------------------------------------------ vectors and index
def read_vectors(cfg: Config) -> np.ndarray:
    """Reassemble the original .npy from its parts; fail if a byte differs from the recorded SHA-256."""
    d = cfg.path("models_dir") / "embeddings"
    man = json.loads((d / f"{slug(selected_embedding(cfg))}.parts.json").read_text(encoding="utf-8"))
    buf = bytearray(man["bytes"])
    view, pos, sha = memoryview(buf), 0, hashlib.sha256()
    for part in man["parts"]:
        with open(d / part, "rb") as f:
            n = f.readinto(view[pos:])
        sha.update(view[pos:pos + n])
        pos += n
    if pos != man["bytes"] or sha.hexdigest() != man["sha256"]:
        raise ValueError("item vectors do not match the recorded SHA-256; re-clone the repository")
    head = io.BytesIO(bytes(view[:4096]))
    if np.lib.format.read_magic(head) != (1, 0):
        raise ValueError("unexpected .npy version")
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(head)
    if fortran or dtype != np.float32:
        raise ValueError("expected C-ordered float32 vectors")
    return np.frombuffer(buf, dtype=dtype, offset=head.tell()).reshape(shape)


def flat_index_and_view(emb: np.ndarray) -> tuple[faiss.Index, np.ndarray]:
    """IndexFlatIP plus a read-only array over the index's own storage (valid while the index lives)."""
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    view = faiss.rev_swig_ptr(index.get_xb(), index.ntotal * index.d).reshape(index.ntotal, index.d)
    view.setflags(write=False)
    return index, view


def load_recommender(cfg: Config) -> Recommender:
    sd = serving_dir(cfg)
    catalog, history = joblib.load(sd / "catalog_history.joblib")
    ids = (cfg.path("models_dir") / "embeddings" / f"{slug(selected_embedding(cfg))}.ids.txt").read_text(encoding="utf-8")
    if ids.split("\n") != list(catalog.product_ids):
        raise ValueError("embedding ids do not match the catalogue")
    index, emb = flat_index_and_view(read_vectors(cfg))
    return Recommender(cfg, catalog, history, emb, index, Ranker.load(cfg.path("models_dir") / "ranker.joblib"),
                       np.load(sd / "cuisine_centroids.npy"))


def locations(rec: Recommender) -> list[str]:
    """Areas offered on the Preferences page: those whose local popularity is in the bundle."""
    return sorted(rec.hist._area_groups)


# ------------------------------------------------------------------ per-visitor database
def visitor_engine(db_path: Path) -> Engine:
    """A private in-memory copy of the demo database. Nothing is ever written to the file."""
    mem = sqlite3.connect(":memory:", check_same_thread=False)
    src = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        src.backup(mem)
    finally:
        src.close()
    # One connection for the whole visit: Streamlit reruns the script in different threads.
    eng = create_engine("sqlite://", creator=lambda: mem, poolclass=StaticPool, future=True)

    @event.listens_for(eng, "connect")
    def _fk_on(dbapi_conn, _):
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    return eng


def held_out(cfg: Config) -> dict:
    p = serving_dir(cfg) / "held_out_test_orders.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
