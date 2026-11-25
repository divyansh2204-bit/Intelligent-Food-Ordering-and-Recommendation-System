"""Choose the embedding model by validation candidate recall (history <= day 61, targets days 62-75).

Writes evaluation/embedding_selection.json and models/selected_embedding.txt.
Usage: python scripts/05_select_embedding_model.py
"""
import json
import time

import numpy as np

from foodrec.config import load_config
from foodrec.data import load_processed
from foodrec.embeddings import load_embeddings
from foodrec.evaluation import build_eval_set
from foodrec.history import Catalog, History
from foodrec.metrics import candidate_recall
from foodrec.retrieval import CandidateGenerator, build_index


def nanmean(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if (~np.isnan(x)).any() else float("nan")


def main():
    cfg = load_config()
    inter, products, vendors = load_processed(cfg)
    cat = Catalog(products, vendors)
    w = cfg.window("validation")
    d = cfg["data"]
    hist = History(inter, cat, w.history_end, d["recent_days"], d["recency_half_life_days"])
    es = build_eval_set(inter, cat, hist, w, cfg["segments"])
    warm = (es.users.n_orders > 0).to_numpy()
    k = cfg["embeddings"]["selection_k"]
    print(f"validation users={len(es):,} warm={warm.sum():,}")
    report = {"window": w.__dict__, "k": k, "n_users": int(len(es)), "n_warm_users": int(warm.sum()), "models": {}}
    reqs = es.requests
    for name in cfg["embeddings"]["candidates"]:
        t = time.time()
        emb = load_embeddings(cfg, name, cat.product_ids)
        gen = CandidateGenerator(cat, hist, emb, build_index(emb, "flat"), cfg.raw)
        fo = gen.faiss_only(reqs, k)
        pools = gen.generate(reqs)
        r = {
            "faiss_only_candidate_recall@k_warm": nanmean([candidate_recall(p, s) for p, s, ok in zip(fo, es.targets, warm) if ok]),
            "faiss_only_candidate_recall@k_new_to_user_targets": nanmean([candidate_recall(p, s) for p, s, ok in zip(fo, es.new_targets, warm) if ok]),
            "faiss_only_candidate_recall@k_new_item_targets": nanmean([candidate_recall(p, s) for p, s, ok in zip(fo, es.new_item_targets, warm) if ok]),
            "full_pool_candidate_recall_all": nanmean([candidate_recall(p.items, s) for p, s in zip(pools, es.targets)]),
            "full_pool_candidate_recall_warm": nanmean([candidate_recall(p.items, s) for p, s, ok in zip(pools, es.targets, warm) if ok]),
            "seconds": round(time.time() - t, 1),
        }
        report["models"][name] = r
        print(name, json.dumps(r, indent=1))
    best = max(report["models"], key=lambda m: report["models"][m]["faiss_only_candidate_recall@k_warm"])
    report["selected"] = best
    report["criterion"] = "highest FAISS-only candidate recall@k on validation warm users"
    (cfg.path("eval_dir") / "embedding_selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (cfg.path("models_dir") / "selected_embedding.txt").write_text(best, encoding="utf-8")
    print("selected:", best)


if __name__ == "__main__":
    main()
