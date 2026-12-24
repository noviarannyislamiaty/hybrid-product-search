# Hybrid Product Search: BM25 + Vectors + Rerank

A complete, offline product search engine for a fictional online home-goods store:
BM25 written from scratch, dense retrieval with LSA embeddings, reciprocal rank fusion,
query understanding (spelling correction, synonyms, filters parsed from the query),
business-rule reranking, facets and autocomplete. It ships with an offline evaluation
harness (nDCG@10, MRR, Recall@20, latency), a FastAPI service and a CLI.

All data is synthetic: 1,500 generated products with invented collection names. No real
brands, no scraping.

![Demo query](docs/demo_query.png)

## The client problem

A typical small or mid-size store runs plain keyword search, and it fails in predictable ways:

- **Vocabulary mismatch.** A shopper types "couch"; the catalogue says "Sofa" or "Settee".
  "Blue" misses products titled "Navy" or "Cobalt".
- **Typos.** "velvat sofa", "cofee table marbel" and "rattn armchiar" return weak or wrong results.
- **Constraints in the query are ignored.** "rug under $100 in stock" is treated as words, so
  expensive or sold-out items show up.
- **Business context is missing.** Out-of-stock and low-margin items rank the same as
  sellable ones.
- **No way to measure changes.** Without a labelled query set, every ranking tweak is a guess.

## The solution

```
query ──► Query understanding ─────────────────────────────────────────────┐
          • spelling correction (Damerau-Levenshtein over catalogue vocab)  │
          • synonym expansion (couch→sofa, navy→blue, ...) at weight 0.5    │
          • filter parsing: price ranges, "in stock", colours, materials    │
          • category detection (longest phrase first)                       │
                                                                            ▼
          ┌── BM25 (from scratch, inverted index, weighted query terms) ──┐
          │                                                               ├─► RRF (k=60) ─► hard filters
          └── Dense: TF-IDF word+char n-grams → SVD (LSA, 192-d) cosine ──┘                (relaxed if <k hits)
                                                                                                  │
                         facets + top-k ◄── rerank: category/colour/material agreement ◄──────────┘
                                             + margin, rating, out-of-stock penalty, pinned SKUs
```

| Module | What it does |
|---|---|
| `hybrid_search/catalog.py` | Seeded generator for 24 categories, 10 colours with shade names, materials, styles, price, stock, margin, rating |
| `hybrid_search/bm25.py` | Okapi BM25 (k1=1.2, b=0.75) on an inverted index with numpy postings; accepts weighted terms for synonym expansion |
| `hybrid_search/dense.py` | LSA encoder (word uni/bi-grams + char 3–4-grams → TruncatedSVD). An optional `SentenceTransformerEncoder` adapter can replace it; it is never imported by default |
| `hybrid_search/query.py` | Edit distance, spelling corrector, synonym map, price/stock/colour/material parser, category detector |
| `hybrid_search/fusion.py` | Reciprocal rank fusion with optional weights |
| `hybrid_search/rerank.py` | Transparent rerank: attribute agreement plus small business boosts (margin, rating), out-of-stock penalty, pin list |
| `hybrid_search/facets.py` | Category / colour / material / price-bucket / availability counts over the top 100 candidates |
| `hybrid_search/autocomplete.py` | Prefix suggestions from title n-grams, binary search over a sorted phrase list |
| `hybrid_search/engine.py` | Pipeline with five modes: `bm25`, `dense`, `hybrid`, `hybrid_qu`, `full` |
| `hybrid_search/evaluation.py` | 60 labelled queries, rule-based graded relevance, nDCG/MRR/Recall, latency benchmark |
| `hybrid_search/api.py` | FastAPI: `/search`, `/autocomplete`, `/products/{id}`, `/health` |
| `hybrid_search/cli.py` | `search`, `suggest`, `compare` commands |

Filters work like a real storefront: parsed constraints are applied as hard filters, and if
they leave fewer than `k` products the engine relaxes them in a fixed order (material, colour,
stock, price) and reports which ones it relaxed in `relaxed_filters`.

## How to run

```bash
python3 -m pip install -r requirements.txt

python3 scripts/generate_data.py      # data/catalog.csv, data/queries.json, data/qrels.json
python3 scripts/run_evaluation.py     # docs/results.json + docs/results.md
python3 scripts/make_figures.py       # docs/*.png
python3 -m pytest -q                  # 60 tests

# CLI
python3 -m hybrid_search.cli search "navy couch under \$900" -k 5
python3 -m hybrid_search.cli compare "bleu rug"
python3 -m hybrid_search.cli suggest "cast ir"

# API
uvicorn hybrid_search.api:app --port 8000
curl "http://127.0.0.1:8000/search?q=grey%20carpet%20under%20%24200&k=5"
curl "http://127.0.0.1:8000/search?q=mug&in_stock=true&color=green"
curl "http://127.0.0.1:8000/autocomplete?q=lin"
```

## Measured results

Measured with `scripts/run_evaluation.py` on 1,500 products and 60 queries (12 each of
exact, synonym, typo, filter and descriptive). Single thread, in-process, x86_64, Python 3.13.
Index build time: 0.77 s.

| Pipeline | nDCG@10 | MRR | Recall@20 | p50 ms | p95 ms | Top-10 in stock |
|---|---|---|---|---|---|---|
| BM25 | 0.779 | 0.804 | 0.677 | 0.29 | 0.35 | 81.2% |
| Dense (LSA) | 0.788 | 0.831 | 0.635 | 3.09 | 3.17 | 83.8% |
| Hybrid (RRF) | 0.793 | 0.842 | 0.683 | 3.99 | 4.37 | 83.7% |
| Hybrid + query understanding | 0.901 | 0.976 | 0.979 | 4.21 | 6.33 | 84.2% |
| **Hybrid + QU + rerank** | **0.932** | **0.992** | **0.981** | 5.27 | 6.70 | **96.8%** |

![Metrics](docs/metrics_comparison.png)

nDCG@10 by query type:

| Pipeline | exact | synonym | typo | filter | descriptive |
|---|---|---|---|---|---|
| BM25 | 0.989 | 0.710 | 0.607 | 0.637 | 0.881 |
| Dense (LSA) | 0.899 | 0.703 | 0.893 | 0.581 | 0.854 |
| Hybrid (RRF) | 0.934 | 0.708 | 0.834 | 0.589 | 0.870 |
| Hybrid + query understanding | 0.988 | 0.819 | 0.980 | 0.862 | 0.856 |
| Hybrid + QU + rerank | 0.985 | 0.891 | 0.981 | 0.909 | 0.888 |

![nDCG by type](docs/ndcg_by_query_type.png)
![Latency](docs/latency.png)

What the numbers show:

- BM25 is the best single retriever on exact wording (0.989) but drops to 0.607 on typos.
  The LSA retriever, thanks to character n-grams, reaches 0.893 on typos.
- Plain RRF fusion gains little overall here (0.793 vs 0.779 nDCG@10). It is a safer
  default than either retriever alone, but it does not solve filters or synonyms.
- Query understanding gives the largest jump (nDCG@10 0.793 → 0.901; Recall@20 0.683 → 0.979),
  mostly on typo and filter queries.
- The rerank stage adds +0.031 nDCG@10 and raises the share of in-stock items in the top 10
  from 84.2% to 96.8%. Mean margin in the top 10 stays about the same (0.315 → 0.319), because
  the margin boost is kept small on purpose.
- The full pipeline runs at about 5 ms p50 per query on 1,500 products. Autocomplete takes
  under 0.01 ms per prefix.

### Read these numbers honestly

- **The relevance labels are self-constructed.** I wrote the 60 queries myself. Each one has a
  structured intent (category, colour, material, style, price, stock), and every product is
  graded by rule against that intent: 3 = everything matches, 2 = one soft attribute differs,
  1 = right category but more differs or a price/stock constraint fails, 0 = wrong category.
  These are not judgements from real shoppers.
- **Part of the query-understanding gain comes from how the test is built.** The parser and
  the labels use the same attribute vocabulary (for example "navy" → blue). On a real catalogue
  with messier attributes, expect a smaller gain. The value of the harness is that it lets you
  compare pipelines on the same footing and catch regressions.
- MRR and Recall@20 count only grade-3 (exact intent) items. Recall@20 is capped: it is divided
  by min(#grade-3 items, 20).
- Latency is in-process Python on one machine. It excludes HTTP overhead and will vary with
  hardware.

## Tests

`python3 -m pytest -q` runs 60 tests. They cover BM25 maths (idf ordering, tf saturation,
weighted terms), the dense index, RRF, edit distance, spelling, synonym and filter parsing,
category detection, every engine mode, filter enforcement and relaxation, rerank rules,
facets, autocomplete, metrics and grading, the API (via TestClient) and the CLI.

## Adapting it to a real store

1. Replace `load_catalog` with your product feed (CSV, database or PIM export).
2. Extend `SYNONYM_GROUPS` and the colour/material lists from your search logs.
3. Replace the self-built query set with judged queries from real logs or click data, and keep
   `run_evaluation.py` as a regression gate.
4. Swap in `SentenceTransformerEncoder` (or a vector DB) when the catalogue outgrows LSA, and
   tune the `RerankConfig` weights with the merchandising team.

## Project layout

```
hybrid_search/   library code (engine, retrievers, query understanding, API, CLI)
scripts/         generate_data.py, run_evaluation.py, make_figures.py
data/            catalog.csv, queries.json, qrels.json (generated)
docs/            results.json, results.md, PNG figures (generated)
tests/           pytest suite
```
