"""Build and save the FAISS index for the selected embedding model.

Usage: python scripts/06_build_faiss_index.py
"""
import time

from foodrec.config import load_config
from foodrec.data import load_processed
from foodrec.embeddings import load_embeddings
from foodrec.history import Catalog
from foodrec.pipeline import index_path, selected_embedding
from foodrec.retrieval import build_index, save_index


def main():
    cfg = load_config()
    _, products, vendors = load_processed(cfg)
    cat = Catalog(products, vendors)
    name = selected_embedding(cfg)
    emb = load_embeddings(cfg, name, cat.product_ids)
    r = cfg["retrieval"]
    t = time.time()
    idx = build_index(emb, r["index_type"], r["ivf_nlist"], r["ivf_nprobe"])
    save_index(idx, index_path(cfg, name))
    print(f"{name}: {r['index_type']} index with {idx.ntotal:,} vectors in {time.time()-t:.1f}s -> {index_path(cfg, name)}")


if __name__ == "__main__":
    main()
