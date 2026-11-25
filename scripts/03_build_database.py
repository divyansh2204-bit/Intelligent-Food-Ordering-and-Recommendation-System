"""(Re)build the SQLite database from processed DHRD data. Drops simulated orders.

Usage: python scripts/03_build_database.py
"""
import time

from foodrec.config import load_config
from foodrec.data import load_processed
from foodrec.db import create_schema, load_dataset, make_engine


def main():
    cfg = load_config()
    path = cfg.path("db_path")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    t = time.time()
    eng = make_engine(path)
    create_schema(eng)
    counts = load_dataset(eng, *load_processed(cfg))
    print(counts, f"{time.time()-t:.1f}s ->", path)


if __name__ == "__main__":
    main()
