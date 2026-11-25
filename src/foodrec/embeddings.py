"""Sentence-Transformer item embeddings (name + cuisine), cached as .npy under models/."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Config


def slug(model_name: str) -> str:
    return model_name.split("/")[-1]


def best_device() -> str:
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # pragma: no cover
        pass
    return "cpu"


def load_model(model_name: str, device: str | None = None):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name, device=device or best_device())


def encode_texts(model, texts: list[str], batch_size: int = 512) -> np.ndarray:
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
                       convert_to_numpy=True)
    return emb.astype(np.float32)


def embedding_path(cfg: Config, model_name: str) -> Path:
    return cfg.path("models_dir") / "embeddings" / f"{slug(model_name)}.npy"


def ids_path(cfg: Config, model_name: str) -> Path:
    return cfg.path("models_dir") / "embeddings" / f"{slug(model_name)}.ids.txt"


def save_embeddings(cfg: Config, model_name: str, emb: np.ndarray, product_ids) -> None:
    p = embedding_path(cfg, model_name)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, emb)
    ids_path(cfg, model_name).write_text("\n".join(product_ids), encoding="utf-8")


def load_embeddings(cfg: Config, model_name: str, expected_ids=None) -> np.ndarray:
    emb = np.load(embedding_path(cfg, model_name))
    if expected_ids is not None:
        ids = ids_path(cfg, model_name).read_text(encoding="utf-8").split("\n")
        if list(ids) != list(expected_ids):
            raise ValueError("embedding ids do not match the catalogue; re-run scripts/04_build_embeddings.py")
    return emb
