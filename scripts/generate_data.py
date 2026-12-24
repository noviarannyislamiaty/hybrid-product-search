"""Generate the synthetic catalogue and the labelled query set into data/."""
import json

import _path  # noqa: F401
from _path import ROOT
from hybrid_search.catalog import generate_catalog, save_catalog
from hybrid_search.evaluation import QUERIES, build_qrels


def main(n: int = 1500, seed: int = 7):
    products = generate_catalog(n, seed)
    save_catalog(products, ROOT / "data" / "catalog.csv")
    qrels = build_qrels(products)
    payload = [{"qid": q.qid, "query": q.text, "type": q.qtype, "intent": q.intent,
                "n_grade3": sum(1 for g in qrels[q.qid].values() if g == 3),
                "n_grade2": sum(1 for g in qrels[q.qid].values() if g == 2),
                "n_grade1": sum(1 for g in qrels[q.qid].values() if g == 1)} for q in QUERIES]
    (ROOT / "data" / "queries.json").write_text(json.dumps(payload, indent=2))
    (ROOT / "data" / "qrels.json").write_text(json.dumps(qrels, indent=1, sort_keys=True))
    print(f"wrote {len(products)} products, {len(QUERIES)} labelled queries")


if __name__ == "__main__":
    main()
