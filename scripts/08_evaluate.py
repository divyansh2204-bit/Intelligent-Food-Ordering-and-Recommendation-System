"""Offline evaluation on the official DHRD TEST period (history days 0-75 -> targets days 76-89).

Every system is evaluated on exactly the same users, targets and constraints.
Writes evaluation/results_summary.csv, evaluation/results.json and evaluation/EVALUATION_REPORT.md.
Usage: python scripts/08_evaluate.py [--max-users N]
"""
import argparse
import copy
import json
import time

import numpy as np
import pandas as pd

from foodrec import baselines
from foodrec.config import load_config
from foodrec.evaluation import SEGMENTS, build_eval_set, score_system, summarise
from foodrec.metrics import candidate_recall, paired_bootstrap_diff
from foodrec.pipeline import load_assets, run_two_stage, window_generator
from foodrec.ranking import Ranker
from foodrec.retrieval import CandidateGenerator

SYSTEMS = ["popularity", "content", "reorder", "two_stage_ranker_only", "two_stage"]
LABEL = {"popularity": "Popularity (local)", "content": "Content (FAISS)", "reorder": "Re-order",
         "two_stage_ranker_only": "Two-stage, ranker for all users",
         "two_stage": "Two-stage + cold-start strategy"}


def fmt(m, lo, hi):
    return f"{m:.4f} [{lo:.4f}, {hi:.4f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-users", type=int, default=None)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config()
    ev = cfg["evaluation"]
    ks, K, nb, seed = ev["k_list"], ev["main_k"], ev["bootstrap_samples"], ev["seed"]
    a = load_assets(cfg)
    ranker = Ranker.load(cfg.path("models_dir") / "ranker.joblib")
    gen = window_generator(cfg, a, "test")
    w = cfg.window("test")
    es = build_eval_set(a.inter, a.catalog, gen.hist, w, cfg["segments"], max_users=args.max_users)
    reqs = es.requests
    print(f"test users={len(es):,} {es.users.segment.value_counts().to_dict()} {time.time()-t0:.0f}s")

    L = 100  # lists of length 100 so recall@100 doubles as candidate recall@100 for every system
    recs = {"popularity": baselines.popularity(gen, reqs, L), "content": baselines.content(gen, reqs, L),
            "reorder": baselines.reorder(gen, reqs, L)}
    recs["two_stage"], recs["two_stage_ranker_only"], pools = run_two_stage(gen, ranker, es, L)
    print(f"recommendations done {time.time()-t0:.0f}s")
    per = {s: score_system(es, recs[s], ks + [L], pools if s.startswith("two_stage") else None) for s in SYSTEMS}

    metrics = ([f"{m}@{k}" for k in ks for m in ["precision", "recall", "ndcg", "mrr", "hit_rate"]]
               + [f"recall@{L}", f"recall_repeat@{K}", f"recall_newtouser@{K}", f"recall_repeat@{L}",
                  f"recall_newtouser@{L}", "candidate_recall", "candidate_recall_repeat", "candidate_recall_newtouser",
                  "candidate_recall_newitem"])
    summ = summarise(es, per, metrics, nb, seed)
    summ.to_csv(cfg.path("eval_dir") / "results_summary.csv", index=False)

    # paired differences: two-stage minus each baseline
    diffs = []
    segmask = {"all": np.ones(len(es), bool)} | {s: (es.users.segment == s).to_numpy() for s in SEGMENTS}
    for base in ["reorder", "popularity", "content", "two_stage_ranker_only"]:
        for seg, m in segmask.items():
            for met in [f"recall@{K}", f"ndcg@{K}", f"mrr@{K}", f"recall_repeat@{K}", f"recall_newtouser@{K}"]:
                d, lo, hi = paired_bootstrap_diff(per["two_stage"][met][m], per[base][met][m], nb, seed)
                diffs.append({"baseline": base, "segment": seg, "metric": met, "diff": d, "ci_low": lo, "ci_high": hi,
                              "significant": bool(lo > 0 or hi < 0)})
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(cfg.path("eval_dir") / "paired_differences.csv", index=False)
    print(f"bootstrap done {time.time()-t0:.0f}s")

    # retrieval ablation: candidate recall of the pool with one source removed
    abl = {}
    sub = np.random.default_rng(seed).choice(len(es), size=min(10000, len(es)), replace=False)
    sreqs = [reqs[i] for i in sub]
    stargets = [es.targets[i] for i in sub]
    for name, srcs in [("full pool", ("hist", "vendor", "pop", "faiss")), ("without faiss", ("hist", "vendor", "pop")),
                       ("without vendor", ("hist", "pop", "faiss")), ("without history", ("vendor", "pop", "faiss")),
                       ("without popularity", ("hist", "vendor", "faiss")), ("popularity only", ("pop",))]:
        ps = gen.generate(sreqs, sources=srcs)
        abl[name] = float(np.nanmean([candidate_recall(p.items, t) for p, t in zip(ps, stargets)]))
    for label, upd in [("full pool, size 50", {"pool_size": 50}), ("full pool, size 200", {"pool_size": 200}),
                       ("FAISS uncapped, similarity order (initial design)", {"faiss_cap": 100, "faiss_order": "similarity"})]:
        raw = copy.deepcopy(cfg.raw)
        raw["retrieval"].update(upd)
        g2 = CandidateGenerator(a.catalog, gen.hist, a.emb, a.index, raw)
        ps = g2.generate(sreqs)
        abl[label] = float(np.nanmean([candidate_recall(p.items, t) for p, t in zip(ps, stargets)]))
    print("ablation", abl)

    # error analysis for the two-stage system at K
    ea = {}
    tot = in_pool_miss = not_in_pool = hit = 0
    by_type = {"repeat": [0, 0], "new_to_user": [0, 0], "new_item": [0, 0]}
    infeasible = 0
    dist_cache = {}
    for u, (r, p, t, rep, newi) in enumerate(zip(recs["two_stage"], pools, es.targets, es.repeat_targets,
                                                 es.new_item_targets)):
        top = set(r[:K]); ps = set(map(int, p))
        g = es.users.geohash.iat[u]
        if g not in dist_cache:
            dist_cache[g] = a.catalog.item_distance(g)
        for i in t:
            tot += 1
            if i in top:
                hit += 1
            elif i in ps:
                in_pool_miss += 1
            else:
                not_in_pool += 1
                if dist_cache[g][i] > cfg["retrieval"]["feasibility_km"]:
                    infeasible += 1
            typ = "repeat" if i in rep else "new_to_user"
            by_type[typ][0] += 1; by_type[typ][1] += int(i in top)
            if i in newi:
                by_type["new_item"][0] += 1; by_type["new_item"][1] += int(i in top)
    ea["targets_total"] = tot
    ea["hit_in_top_k"] = hit / tot
    ea["in_pool_ranked_below_k"] = in_pool_miss / tot
    ea["not_retrieved"] = not_in_pool / tot
    ea["not_retrieved_because_outside_radius"] = infeasible / tot
    ea["target_type_share_and_hit_rate"] = {k: {"share": v[0] / tot, "hit_rate": v[1] / max(v[0], 1)} for k, v in by_type.items()}
    zero = {s: float(np.mean(per["two_stage"][f"hit_rate@{K}"][segmask[s]] == 0)) for s in segmask}
    ea["users_with_zero_hits_at_k"] = zero
    # by target cuisine
    cz = {}
    for r, t in zip(recs["two_stage"], es.targets):
        top = set(r[:K])
        for i in t:
            c = a.catalog.cuisines[a.catalog.item_cuisine[i]]
            x = cz.setdefault(c, [0, 0]); x[0] += 1; x[1] += int(i in top)
    ea["hit_rate_by_target_cuisine"] = {c: {"targets": v[0], "hit_rate": v[1] / v[0]} for c, v in
                                        sorted(cz.items(), key=lambda kv: -kv[1][0])[:15]}
    # by number of targets
    nt = np.array([len(t) for t in es.targets])
    ea["recall_at_k_by_target_count"] = {b: float(np.nanmean(per["two_stage"][f"recall@{K}"][(nt >= lo) & (nt <= hi)]))
                                         for b, lo, hi in [("1", 1, 1), ("2-3", 2, 3), ("4-6", 4, 6), ("7+", 7, 10**6)]}
    # where does the ranker change the re-order baseline's outcome
    rs = per["two_stage"][f"hit_rate@{K}"]; rb = per["reorder"][f"hit_rate@{K}"]
    ea["users_two_stage_hit_reorder_miss"] = float(np.mean((rs == 1) & (rb == 0)))
    ea["users_reorder_hit_two_stage_miss"] = float(np.mean((rs == 0) & (rb == 1)))

    out = {"window": w.__dict__, "n_users": len(es), "segments": es.users.segment.value_counts().to_dict(),
           "n_targets": int(nt.sum()), "mean_targets_per_user": float(nt.mean()),
           "embedding_model": a.model_name, "ranker": ranker.kind, "ranker_meta": ranker.meta,
           "retrieval": cfg["retrieval"], "ablation_candidate_recall_10k_users": abl, "error_analysis": ea,
           "seconds": round(time.time() - t0, 1)}
    (cfg.path("eval_dir") / "results.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    write_report(cfg, out, summ, diffs, K, L)
    print(f"done {time.time()-t0:.0f}s")


def write_report(cfg, out, summ, diffs, K, L):
    def table(metrics, seg="all"):
        lines = ["| system | " + " | ".join(metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
        for s in SYSTEMS:
            row = [LABEL[s]]
            for m in metrics:
                r = summ[(summ.system == s) & (summ.segment == seg) & (summ.metric == m)]
                row.append(fmt(r["mean"].iat[0], r.ci_low.iat[0], r.ci_high.iat[0]) if len(r) else "–")
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    def n_users(metric, seg):
        r = summ[(summ.system == "two_stage") & (summ.segment == seg) & (summ.metric == metric)]
        return int(r.n_users.iat[0]) if len(r) else 0

    md = ["# Offline evaluation report (official DHRD test period)", "",
          "Generated by `scripts/08_evaluate.py`. Real Delivery Hero orders; no synthetic interactions. "
          "Values are means over users with 95% bootstrap confidence intervals (1,000 resamples of users).", "",
          f"- History: days 0–{out['window']['history_end']}; targets: distinct recommendable items ordered in days "
          f"{out['window']['target_start']}–{out['window']['target_end']}.",
          f"- Users: **{out['n_users']:,}** ({', '.join(f'{k}: {v:,}' for k, v in out['segments'].items())}); "
          f"targets: {out['n_targets']:,} (mean {out['mean_targets_per_user']:.2f} per user).",
          f"- Embedding model: `{out['embedding_model']}`; ranker: `{out['ranker']}`; candidate pool: {out['retrieval']['pool_size']} items within "
          f"{out['retrieval']['feasibility_km']} km.",
          f"- Recall@{L} of a length-{L} list is reported as **Candidate Recall@{L}** for every system (for the two-stage system it is the retrieval pool).", "",
          f"## Overall (K = {K})", "", table([f"precision@{K}", f"recall@{K}", f"ndcg@{K}", f"mrr@{K}", f"hit_rate@{K}"]), "",
          "## Other cut-offs", "", table(["recall@5", "ndcg@5", "recall@20", "ndcg@20", f"recall@{L}"]), ""]
    for seg in SEGMENTS:
        md += [f"## Segment: {seg} (n = {n_users(f'recall@{K}', seg):,})", "",
               table([f"recall@{K}", f"ndcg@{K}", f"mrr@{K}", f"recall@{L}"], seg), ""]
    md += ["## Repeat vs new-to-user targets (users with history)", "",
           f"`recall_repeat` only counts targets the user had ordered before (n = {n_users(f'recall_repeat@{K}', 'all'):,} users with ≥1 such target); "
           f"`recall_newtouser` only counts targets new to that user (n = {n_users(f'recall_newtouser@{K}', 'all'):,}, includes new users).", "",
           table([f"recall_repeat@{K}", f"recall_newtouser@{K}", f"recall_repeat@{L}", f"recall_newtouser@{L}"]), "",
           "## Two-stage minus baseline (paired bootstrap over the same users)", "",
           "| baseline | segment | metric | difference [95% CI] | significant |", "|---|---|---|---|---|"]
    for _, r in diffs.iterrows():
        md.append(f"| {r.baseline} | {r.segment} | {r.metric} | {r['diff']:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}] | {'yes' if r.significant else 'no'} |")
    ab = out["ablation_candidate_recall_10k_users"]
    md += ["", "## Retrieval ablation (candidate recall of the pool, random 10,000 test users)", "",
           "| pool | candidate recall |", "|---|---|"] + [f"| {k} | {v:.4f} |" for k, v in ab.items()]
    ea = out["error_analysis"]
    md += ["", f"## Error analysis (two-stage, K = {K})", "",
           f"- Of {ea['targets_total']:,} target items: {ea['hit_in_top_k']:.1%} hit in the top {K}; "
           f"{ea['in_pool_ranked_below_k']:.1%} were retrieved but ranked below {K}; **{ea['not_retrieved']:.1%} were never retrieved** "
           f"({ea['not_retrieved_because_outside_radius']:.1%} because the vendor is outside the feasibility radius).",
           "- Target types: " + "; ".join(f"{k}: {v['share']:.1%} of targets, hit rate {v['hit_rate']:.1%}"
                                          for k, v in ea["target_type_share_and_hit_rate"].items()) + ".",
           "- Users with zero hits in the top K: " + ", ".join(f"{k} {v:.1%}" for k, v in ea["users_with_zero_hits_at_k"].items()) + ".",
           f"- Users where the two-stage system hits and re-order misses: {ea['users_two_stage_hit_reorder_miss']:.2%}; the reverse: {ea['users_reorder_hit_two_stage_miss']:.2%}.",
           "- Recall@K by number of targets: " + ", ".join(f"{k}: {v:.3f}" for k, v in ea["recall_at_k_by_target_count"].items()) + ".",
           "", "| target cuisine | targets | hit rate@K |", "|---|---|---|"]
    md += [f"| {c} | {v['targets']:,} | {v['hit_rate']:.3f} |" for c, v in ea["hit_rate_by_target_cuisine"].items()]
    md += ["", "## Caveats", "",
           "- Offline, implicit-feedback evaluation: an item not ordered is not necessarily irrelevant; customers could only order what they saw in the real app, so the logs carry that app's exposure bias.",
           "- One city, 90 relative days. Results may not transfer to other markets or to online A/B outcomes.",
           "- Generic options/add-ons are excluded from targets (see data_profile.md); priced toppings remain and inflate some popularity signals.", ""]
    (cfg.path("eval_dir") / "EVALUATION_REPORT.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
