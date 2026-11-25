"""Encode every recommendable item (name + vendor cuisine) with each candidate embedding model.

Usage: python scripts/04_build_embeddings.py [--models name ...]
"""
import argparse
import time

from foodrec.config import load_config
from foodrec.data import load_processed
from foodrec.embeddings import best_device, encode_texts, load_model, save_embeddings
from foodrec.history import Catalog


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=cfg["embeddings"]["candidates"])
    args = ap.parse_args()
    _, products, vendors = load_processed(cfg)
    cat = Catalog(products, vendors)
    texts = cat.text()
    print(f"{len(texts):,} recommendable items; device={best_device()}; example: {texts[:3]}")
    for name in args.models:
        t = time.time()
        model = load_model(name)
        emb = encode_texts(model, texts, cfg["embeddings"]["batch_size"])
        save_embeddings(cfg, name, emb, cat.product_ids)
        print(f"{name}: shape={emb.shape} in {time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
