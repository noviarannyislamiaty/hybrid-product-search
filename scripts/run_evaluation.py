"""Offline evaluation + latency benchmark. Writes docs/results.json and docs/results.md."""
import json
import platform
import time
from statistics import mean

import _path  # noqa: F401
from _path import ROOT
from hybrid_search.catalog import load_catalog
from hybrid_search.engine import MODES, SearchEngine
from hybrid_search.evaluation import QUERIES, build_qrels, evaluate, latency_benchmark

LABELS = {"bm25": "BM25", "dense": "Dense (LSA)", "hybrid": "Hybrid (RRF)",
          "hybrid_qu": "Hybrid + query understanding", "full": "Hybrid + QU + rerank"}


def business_stats(engine, mode):
    in_stock, margin = [], []
    for q in QUERIES:
        hits = engine.search(q.text, k=10, mode=mode).hits
        prods = [engine.product(h.id) for h in hits]
        in_stock.append(mean(p.stock > 0 for p in prods) if prods else 0)
        margin.append(mean(p.margin for p in prods) if prods else 0)
    return {"top10_in_stock_rate": mean(in_stock), "top10_mean_margin": mean(margin)}


def main():
    products = load_catalog(ROOT / "data" / "catalog.csv")
    t0 = time.perf_counter()
    engine = SearchEngine(products)
    build_s = time.perf_counter() - t0
    qrels = build_qrels(products)
    texts = [q.text for q in QUERIES]
    results = {"n_products": len(products), "n_queries": len(QUERIES), "index_build_seconds": build_s,
               "machine": f"{platform.machine()} / Python {platform.python_version()}", "modes": {}}
    for m in MODES:
        r = evaluate(lambda s, m=m: engine.ranked_ids(s, 20, m), qrels, mode=m)
        lat = latency_benchmark(lambda s, m=m: engine.search(s, k=20, mode=m), texts, repeats=5)
        results["modes"][m] = {"label": LABELS[m], "ndcg10": r.ndcg10, "mrr": r.mrr, "recall20": r.recall20,
                               "by_type": r.by_type(), "latency": lat, **business_stats(engine, m),
                               "per_query": r.per_query}
    lat_ac = latency_benchmark(lambda s: engine.suggest(s), ["so", "blue v", "cast ir", "lin", "rattan a"], 20)
    results["autocomplete_latency"] = lat_ac
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "results.json").write_text(json.dumps(results, indent=1))

    lines = [f"Catalogue: {len(products)} synthetic products, {len(QUERIES)} self-labelled queries. "
             f"Index build: {build_s:.2f} s ({results['machine']}).", "",
             "| Pipeline | nDCG@10 | MRR | Recall@20 | p50 ms | p95 ms | top-10 in stock | top-10 margin |",
             "|---|---|---|---|---|---|---|---|"]
    for m in MODES:
        d = results["modes"][m]
        lines.append(f"| {d['label']} | {d['ndcg10']:.3f} | {d['mrr']:.3f} | {d['recall20']:.3f} | "
                     f"{d['latency']['p50_ms']:.2f} | {d['latency']['p95_ms']:.2f} | "
                     f"{d['top10_in_stock_rate']:.1%} | {d['top10_mean_margin']:.3f} |")
    lines += ["", "nDCG@10 by query type:", "",
              "| Pipeline | " + " | ".join(t for t in results["modes"]["bm25"]["by_type"]) + " |",
              "|---|" + "---|" * len(results["modes"]["bm25"]["by_type"])]
    for m in MODES:
        bt = results["modes"][m]["by_type"]
        lines.append(f"| {LABELS[m]} | " + " | ".join(f"{bt[t]['ndcg10']:.3f}" for t in bt) + " |")
    lines += ["", f"Autocomplete p50 {lat_ac['p50_ms']:.3f} ms, p95 {lat_ac['p95_ms']:.3f} ms."]
    (ROOT / "docs" / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
