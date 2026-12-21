"""Export deploy/bundle/ for the live cloud demo from the local artifacts (which are only read).

- 30 real customers, chosen with a fixed seed, are relabelled "Demo customer A".."Demo customer AD".
- For everyone else only item/vendor/area totals are kept, with no customer-level rows.
- Item vectors keep their exact float32 bytes, split into parts and checked by SHA-256.
- The real-ID mapping is written to data/private/ (gitignored) and never to the bundle.

Usage: python scripts/export_demo_bundle.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sqlite3  # noqa: E402
import string  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from foodrec import cloud, db  # noqa: E402
from foodrec.config import REPO_ROOT, load_config  # noqa: E402
from foodrec.embeddings import embedding_path, ids_path, load_embeddings, slug  # noqa: E402
from foodrec.evaluation import build_eval_set  # noqa: E402
from foodrec.history import History  # noqa: E402
from foodrec.pipeline import Assets, get_index, run_two_stage, selected_embedding, window_generator  # noqa: E402
from foodrec.data import load_processed  # noqa: E402
from foodrec.ranking import Ranker  # noqa: E402
from foodrec.recommender import GUEST_ID  # noqa: E402

SEED = 42
MIN_AREA_CUSTOMERS = 20
PART_BYTES = 45 * 1024 * 1024   # under GitHub's 50 MB warning as well as the 95 MB limit
MAX_ORDERS = 40
GROUPS = [("re-orderer", 8), ("explorer", 8), ("light user", 8), ("regular", 6)]
EVAL_FILES = ["results.json", "results_summary.csv", "paired_differences.csv", "data_profile.json",
              "embedding_selection.json", "ranker_validation.json"]
MAPPING = REPO_ROOT / "data" / "private" / "demo_customer_mapping.json"


def labels(n: int) -> list[str]:
    a = string.ascii_uppercase
    return [f"Demo customer {(a[i // 26 - 1] if i >= 26 else '') + a[i % 26]}" for i in range(n)]


def choose_customers(inter: pd.DataFrame, cat, test_day: int) -> tuple[list[tuple[str, str]], set[str]]:
    """[(real id, group)] and the areas with enough customers."""
    area_n = inter.groupby("geohash").customer_id.nunique()
    big = set(area_n[area_n >= MIN_AREA_CUSTOMERS].index)
    in_big = inter.assign(ok=inter.geohash.isin(big)).groupby("customer_id").ok.all()
    items = inter[inter.product_id.isin(cat.pid2idx)]
    before, after = items[items.day < test_day], items[items.day >= test_day]
    f = pd.DataFrame({"orders": inter.groupby("customer_id").order_id.nunique(),
                      "before": before.groupby("customer_id").order_id.nunique()})
    pairs = after[["customer_id", "product_id"]].drop_duplicates().merge(
        before[["customer_id", "product_id"]].drop_duplicates(), how="left", indicator="seen")
    f["targets"] = pairs.groupby("customer_id").size()
    f["repeat"] = pairs.assign(r=pairs.seen == "both").groupby("customer_id").r.mean()
    f = f.fillna({"before": 0, "targets": 0}).sort_index()
    f = f[in_big.reindex(f.index) & (f.orders <= MAX_ORDERS)]
    rule = {
        "re-orderer": (f.before >= 8) & (f.targets >= 2) & (f.repeat >= 0.6),
        "explorer": (f.before >= 3) & (f.targets >= 3) & (f.repeat <= 0.2),
        "light user": f.orders.between(2, 3) & (f.before >= 1),
        "regular": (f.before >= 3) & (f.targets >= 1) & f.repeat.between(0.2, 0.6, inclusive="neither"),
    }
    rng, picked = np.random.default_rng(SEED), []
    for name, n in GROUPS:
        pool = f.index[rule[name] & ~f.index.isin([c for c, _ in picked])].to_numpy()
        picked += [(str(c), name) for c in rng.choice(pool, size=n, replace=False)]
    return picked, big


def trim_history(h: History, ids: list[str], names: list[str], areas: set[str]) -> History:
    """Keep the listed customers' rows (renamed and renumbered) and the totals; drop everyone else."""
    old = np.array([h.uid2idx[c] for c in ids])
    new_of = pd.Series(np.arange(len(old)), index=old)
    t = copy.copy(h)
    t.user_ids = np.array(names, dtype=object)
    t.uid2idx = {n: i for i, n in enumerate(names)}
    for a in ["user_n_orders", "user_last_day", "user_last_geohash", "user_mean_price"]:
        setattr(t, a, getattr(h, a)[old].copy())
    for a in ["user_vendor", "user_cuisine", "user_item"]:
        d = getattr(h, a)
        d = d[d.u.isin(new_of.index)].copy()
        d["u"] = new_of.loc[d.u].to_numpy()
        setattr(t, a, d.reset_index(drop=True))
    t.ui_matrix, t.uv_matrix = h.ui_matrix[old].copy(), h.uv_matrix[old].copy()
    t.area_item = h.area_item[h.area_item.geohash.isin(areas)].reset_index(drop=True)
    t._area_groups = {g: v for g, v in h._area_groups.items() if g in areas}
    t._area_cache = {}
    return t


def write_vectors(src, out_dir, name: str) -> str:
    data = src.read_bytes()
    parts = []
    for i in range(0, len(data), PART_BYTES):
        parts.append(f"{name}.npy.part{len(parts):02d}")
        (out_dir / parts[-1]).write_bytes(data[i:i + PART_BYTES])
    sha = hashlib.sha256(data).hexdigest()
    (out_dir / f"{name}.parts.json").write_text(
        json.dumps({"sha256": sha, "bytes": len(data), "parts": parts}, indent=2), encoding="utf-8")
    return sha


def write_db(path, inter: pd.DataFrame, products: pd.DataFrame, vendors: pd.DataFrame, rename: dict[str, str]) -> dict:
    mine = inter[inter.customer_id.isin(rename)].sort_values(["ts", "order_id"]).copy()
    mine["customer_id"] = mine.customer_id.map(rename)
    # Order numbers and exact times would link straight back to rows of the public dataset.
    mine["order_id"] = pd.factorize(mine.order_id)[0] + 1
    mine["order_time"] = mine.order_time.str[:2] + ":00"
    # The app never lists sizes, add-ons or options, so keep only those in a demo customer's orders.
    menu = products[products.is_recommendable | products.product_id.isin(mine.product_id)]
    eng = db.make_engine(path)
    db.create_schema(eng)
    counts = db.load_dataset(eng, mine, menu, vendors)
    eng.dispose()
    con = sqlite3.connect(path)
    con.execute("VACUUM")
    con.close()
    return counts


def held_out_panel(a: Assets, cfg, ranker: Ranker, picked, names) -> dict:
    """Test-window orders next to the top 10 the system gives when it knows only days 0-75."""
    gen, w = window_generator(cfg, a, "test"), cfg.window("test")
    mine = a.inter[a.inter.customer_id.isin([c for c, _ in picked])]
    es = build_eval_set(mine, a.catalog, gen.hist, w, cfg["segments"])
    recs, _, _ = run_two_stage(gen, ranker, es, cfg["evaluation"]["main_k"])
    rename = {c: n for (c, _), n in zip(picked, names)}
    cat = a.catalog

    def rows(idx, seen):
        return [{"name": str(cat.names[i]), "restaurant": str(cat.vendor_ids[cat.item_vendor[i]]),
                 "cuisine": str(cat.cuisines[cat.item_cuisine[i]]), **seen(i)} for i in idx]
    out = {}
    for j, c in enumerate(es.users.customer_id):
        tg, rep = es.targets[j], es.repeat_targets[j]
        out[rename[c]] = {
            "geohash": str(es.users.geohash[j]),
            "ordered": rows(sorted(tg), lambda i: {"ordered_before": i in rep}),
            "recommended": rows(recs[j], lambda i: {"in_test_orders": i in tg})}
    return {"history_end_day": w.history_end, "test_days": [w.target_start, w.target_end], "customers": out}


def main():
    cfg = load_config()
    out = cloud.BUNDLE
    if out.exists():
        shutil.rmtree(out)   # generated by this script only
    for d in ["serving", "embeddings", "evaluation"]:
        (out / d).mkdir(parents=True)
    models = cfg.path("models_dir")
    cat, hist = joblib.load(models / "serving" / "catalog_history.joblib")
    inter, products, vendors = load_processed(cfg)
    name = selected_embedding(cfg)
    emb = load_embeddings(cfg, name, cat.product_ids)
    if not (models / f"faiss_{slug(name)}.index").exists():
        raise SystemExit("FAISS index missing: run scripts/06_build_faiss_index.py first")
    assets = Assets(inter, cat, emb, get_index(cfg, emb, name), name)

    picked, areas = choose_customers(inter, cat, cfg.window("test").target_start)
    np.random.default_rng(SEED).shuffle(picked)   # mix the groups through the list
    names = labels(len(picked))
    rename = {c: n for (c, _), n in zip(picked, names)}
    MAPPING.parent.mkdir(parents=True, exist_ok=True)
    MAPPING.write_text(json.dumps(rename, indent=1), encoding="utf-8")

    small = trim_history(hist, list(rename), names, areas)
    small.catalog = cat
    joblib.dump((cat, small), out / "serving" / "catalog_history.joblib", compress=3)
    demo = [{"customer_id": GUEST_ID, "label": "New customer (no history)", "segment": "new", "n_orders": 0,
             "geohash": str(inter.geohash.value_counts().index[0]), "is_dataset_user": False}]
    for i, (_, group) in enumerate(picked):
        n = int(small.user_n_orders[i])
        uc = small.user_cuisine[small.user_cuisine.u == i].sort_values("n", ascending=False)
        demo.append({"customer_id": names[i], "label": f"{names[i]} ({group}, {n} orders, mostly {cat.cuisines[int(uc.c.iat[0])]})",
                     "segment": "limited" if n <= cfg["segments"]["limited"][1] else "established", "group": group,
                     "n_orders": n, "geohash": str(small.user_last_geohash[i]), "is_dataset_user": True})
    dump = lambda p, o: p.write_text(json.dumps(o, indent=1, ensure_ascii=False), encoding="utf-8")  # noqa: E731
    dump(out / "serving" / "demo_users.json", demo)
    ranker = Ranker.load(models / "ranker.joblib")
    held = held_out_panel(assets, cfg, ranker, picked, names)
    dump(out / "serving" / "held_out_test_orders.json", held)

    counts = write_db(out / "app_demo.db", inter, products, vendors, rename)
    sha = write_vectors(embedding_path(cfg, name), out / "embeddings", slug(name))
    shutil.copyfile(ids_path(cfg, name), out / "embeddings" / ids_path(cfg, name).name)
    for f in ["ranker.joblib", "selected_embedding.txt", "serving/cuisine_centroids.npy"]:
        shutil.copyfile(models / f, out / f)
    for f in EVAL_FILES:
        shutil.copyfile(cfg.path("eval_dir") / f, out / "evaluation" / f)

    if not np.array_equal(cloud.read_vectors(cloud.cloud_config(out)), emb):
        raise SystemExit("reassembled vectors differ from the original")
    print("vectors SHA-256 (original = reassembled):", sha)
    print("database rows:", counts, "| customers with held-out orders:", len(held["customers"]))
    print("groups:", pd.Series([g for _, g in picked]).value_counts().to_dict(), "| areas kept:", len(small._area_groups))
    files = sorted(p for p in out.rglob("*") if p.is_file())
    for p in files:
        print(f"{p.stat().st_size / 1e6:9.3f} MB  {p.relative_to(REPO_ROOT)}")
    print(f"{sum(p.stat().st_size for p in files) / 1e6:9.3f} MB  total, {len(files)} files")


if __name__ == "__main__":
    main()
