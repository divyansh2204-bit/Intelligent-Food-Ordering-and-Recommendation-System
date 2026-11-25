"""Build artifacts the Streamlit app loads at start-up (no training happens in the app).

- models/serving/catalog_history.joblib : catalogue + point-in-time History over ALL real interactions (days 0-89)
- models/serving/cuisine_centroids.npy  : preference vectors per cuisine (for new users with explicit preferences)
- models/serving/demo_users.json        : real anonymised DHRD customer_ids per segment + one app-only guest profile

Usage: python scripts/09_build_serving_artifacts.py
"""
import json
import time

import joblib
import numpy as np

from foodrec.config import load_config
from foodrec.pipeline import load_assets
from foodrec.history import History
from foodrec.recommender import GUEST_ID, cuisine_centroids, serving_dir


def main():
    t = time.time()
    cfg = load_config()
    a = load_assets(cfg)
    w = cfg.window("serving")
    d = cfg["data"]
    hist = History(a.inter, a.catalog, w.history_end, d["recent_days"], d["recency_half_life_days"])
    sd = serving_dir(cfg)
    sd.mkdir(parents=True, exist_ok=True)
    joblib.dump((a.catalog, hist), sd / "catalog_history.joblib", compress=3)
    np.save(sd / "cuisine_centroids.npy", cuisine_centroids(a.catalog, hist, a.emb))

    rng = np.random.default_rng(7)
    n = hist.user_n_orders
    top_gh = a.inter.geohash.value_counts().index[0]
    demo = [{"customer_id": GUEST_ID, "label": "Guest (new user, no history)", "segment": "new",
             "n_orders": 0, "geohash": top_gh, "is_dataset_user": False}]
    for seg, lo, hi, cnt in [("established", 8, 40, 3), ("limited", 1, 2, 2)]:
        pool = np.flatnonzero((n >= lo) & (n <= hi))
        for u in rng.choice(pool, size=cnt, replace=False):
            cid = str(hist.user_ids[u])
            uc = hist.user_cuisine[hist.user_cuisine.u == u].sort_values("n", ascending=False)
            fav = a.catalog.cuisines[int(uc.c.iat[0])] if len(uc) else "?"
            demo.append({"customer_id": cid, "label": f"Customer {cid} ({seg}, {int(n[u])} orders, mostly {fav})",
                         "segment": seg, "n_orders": int(n[u]), "geohash": str(hist.user_last_geohash[u]),
                         "is_dataset_user": True})
    (sd / "demo_users.json").write_text(json.dumps(demo, indent=2), encoding="utf-8")
    print(json.dumps(demo, indent=1))
    print(f"serving artifacts in {sd} ({time.time()-t:.0f}s)")


if __name__ == "__main__":
    main()
