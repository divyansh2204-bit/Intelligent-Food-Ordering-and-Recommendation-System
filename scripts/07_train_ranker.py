"""Train the stage-2 ranker.

Protocol (all windows lie inside the official TRAIN period, days 0-75):
  window A  ranker_train : history days 0-47 -> targets days 48-61   (fit for model selection)
  window B  validation   : history days 0-61 -> targets days 62-75   (select model / report validation)
  final model            : refit on A + B samples, saved to models/ranker.joblib
The official test period (days 76-89) is never touched here.

Usage: python scripts/07_train_ranker.py
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from foodrec import baselines
from foodrec.config import load_config
from foodrec.evaluation import build_eval_set, score_system
from foodrec.features import FEATURES, FeatureBuilder
from foodrec.pipeline import load_assets, window_generator
from foodrec.ranking import Ranker, label_rows, sample_negatives, top_k_per_user


def window_data(cfg, assets, name, rng, keep_full=False, chunk=4000):
    gen = window_generator(cfg, assets, name)
    es = build_eval_set(assets.inter, assets.catalog, gen.hist, cfg.window(name), cfg["segments"])
    fb = FeatureBuilder(gen)
    reqs = es.requests
    sampled, full, pools_all = [], [], []
    npp = cfg["ranker"]["negatives_per_positive"]
    for s in range(0, len(reqs), chunk):
        rq = reqs[s:s + chunk]
        pools = gen.generate(rq)
        feat = fb.build(rq, pools)
        feat["row_user"] += s
        y = label_rows(feat, es.targets)
        feat["label"] = y
        keep = sample_negatives(feat, y, npp, rng)
        sampled.append(feat.iloc[keep])
        if keep_full:
            full.append(feat)
        pools_all.extend(p.items for p in pools)
    S = pd.concat(sampled, ignore_index=True)
    F = pd.concat(full, ignore_index=True) if keep_full else None
    return gen, es, S, F, pools_all


def main():
    t0 = time.time()
    cfg = load_config()
    rng = np.random.default_rng(cfg["ranker"]["seed"])
    a = load_assets(cfg)
    print(f"assets loaded ({a.model_name}) {time.time()-t0:.0f}s")
    _, esA, SA, _, poolsA = window_data(cfg, a, "ranker_train", rng)
    print(f"window A: users={len(esA):,} sampled rows={len(SA):,} pos={SA.label.mean():.3f} {time.time()-t0:.0f}s")
    genB, esB, SB, FB, poolsB = window_data(cfg, a, "validation", rng, keep_full=True)
    print(f"window B: users={len(esB):,} sampled rows={len(SB):,} full rows={len(FB):,} {time.time()-t0:.0f}s")

    ks = cfg["evaluation"]["k_list"]
    kmax = max(ks)
    mp = cfg["ranker"]["model"] | {"seed": cfg["ranker"]["seed"]}
    results = {}
    models = {}
    per = {}
    for kind, params in [("hgb", mp), ("logreg", {})]:
        t = time.time()
        r = Ranker(kind=kind, params=params).fit(SA, SA.label.to_numpy())
        recs = top_k_per_user(FB, r.score(FB), len(esB), kmax)
        m = score_system(esB, recs, ks, poolsB)
        per[kind] = m
        results[f"two_stage_{kind}"] = {k: float(np.nanmean(v)) for k, v in m.items()}
        models[kind] = r
        print(kind, f"fit+score {time.time()-t:.0f}s", {k: round(results[f'two_stage_{kind}'][k], 4)
                                                       for k in ["recall@10", "ndcg@10", "mrr@10", "candidate_recall"]})
    for bname, fn in [("reorder", baselines.reorder), ("popularity", baselines.popularity), ("content", baselines.content)]:
        recs = fn(genB, esB.requests, kmax)
        m = score_system(esB, recs, ks)
        per[bname] = m
        results[bname] = {k: float(np.nanmean(v)) for k, v in m.items()}
        print(bname, {k: round(results[bname][k], 4) for k in ["recall@10", "ndcg@10", "mrr@10"]})
    best = max(["hgb", "logreg"], key=lambda k: results[f"two_stage_{k}"]["ndcg@10"])
    print("selected ranker:", best)
    # per-segment validation numbers; used to choose the new-user strategy (see foodrec.coldstart)
    seg = esB.users.segment.to_numpy()
    by_segment = {name: {sg: {met: float(np.nanmean(m[met][seg == sg])) for met in ["recall@10", "ndcg@10", "mrr@10"]}
                         for sg in ["new", "limited", "established"]} for name, m in per.items()}
    new_rank = by_segment[best]["new"]["ndcg@10"]
    new_pop = by_segment["popularity"]["new"]["ndcg@10"]
    new_user_strategy = {"ranker_ndcg@10_new_users": new_rank, "popularity_ndcg@10_new_users": new_pop,
                         "chosen": "popularity" if new_pop >= new_rank else "ranker"}
    print("new-user strategy:", new_user_strategy)

    # permutation importance on a user subset of window B (full pools)
    sub_users = rng.choice(len(esB), size=min(3000, len(esB)), replace=False)
    sub = FB[FB.row_user.isin(sub_users)]
    pi = permutation_importance(models[best].model, sub[models[best].features], sub.label, scoring="average_precision",
                                n_repeats=3, random_state=0, n_jobs=1)
    imp = sorted(zip(models[best].features, pi.importances_mean.tolist(), pi.importances_std.tolist()),
                 key=lambda x: -x[1])

    # final refit on A + B
    SAB = pd.concat([SA, SB], ignore_index=True)
    final = Ranker(kind=best, params=mp if best == "hgb" else {}).fit(SAB, SAB.label.to_numpy())
    final.meta = {
        "embedding_model": a.model_name, "trained_on_windows": ["ranker_train", "validation"],
        "windows": {n: cfg.window(n).__dict__ for n in ["ranker_train", "validation"]},
        "n_training_rows": int(len(SAB)), "positive_rate": float(SAB.label.mean()),
        "n_training_users": int(SA.row_user.nunique() + SB.row_user.nunique()),
        "negatives_per_positive": cfg["ranker"]["negatives_per_positive"],
    }
    path = cfg.path("models_dir") / "ranker.joblib"
    final.save(path)
    report = {
        "protocol": "fit on window A, evaluate on window B (validation), final model refit on A+B",
        "window_A_users": len(esA), "window_A_sampled_rows": int(len(SA)), "window_A_positive_rate": float(SA.label.mean()),
        "window_B_users": len(esB), "window_B_sampled_rows": int(len(SB)),
        "window_B_full_candidate_rows": int(len(FB)),
        "validation_results": results, "validation_by_segment": by_segment, "selected_ranker": best,
        "new_user_strategy": new_user_strategy,
        "permutation_importance_average_precision": [{"feature": f, "mean": m, "std": s} for f, m, s in imp],
        "final_model": final.meta, "features": FEATURES,
        "seconds": round(time.time() - t0, 1),
    }
    (cfg.path("eval_dir") / "ranker_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {path}; total {time.time()-t0:.0f}s")
    print("top features:", [(f, round(m, 4)) for f, m, _ in imp[:12]])


if __name__ == "__main__":
    main()
