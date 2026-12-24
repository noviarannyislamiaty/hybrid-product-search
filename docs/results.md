Catalogue: 1500 synthetic products, 60 self-labelled queries. Index build: 0.77 s (x86_64 / Python 3.13.18).

| Pipeline | nDCG@10 | MRR | Recall@20 | p50 ms | p95 ms | top-10 in stock | top-10 margin |
|---|---|---|---|---|---|---|---|
| BM25 | 0.779 | 0.804 | 0.677 | 0.29 | 0.35 | 81.2% | 0.309 |
| Dense (LSA) | 0.788 | 0.831 | 0.635 | 3.09 | 3.17 | 83.8% | 0.319 |
| Hybrid (RRF) | 0.793 | 0.842 | 0.683 | 3.99 | 4.37 | 83.7% | 0.323 |
| Hybrid + query understanding | 0.901 | 0.976 | 0.979 | 4.21 | 6.33 | 84.2% | 0.315 |
| Hybrid + QU + rerank | 0.932 | 0.992 | 0.981 | 5.27 | 6.70 | 96.8% | 0.319 |

nDCG@10 by query type:

| Pipeline | exact | synonym | typo | filter | descriptive |
|---|---|---|---|---|---|
| BM25 | 0.989 | 0.710 | 0.607 | 0.637 | 0.881 |
| Dense (LSA) | 0.899 | 0.703 | 0.893 | 0.581 | 0.854 |
| Hybrid (RRF) | 0.934 | 0.708 | 0.834 | 0.589 | 0.870 |
| Hybrid + query understanding | 0.988 | 0.819 | 0.980 | 0.862 | 0.856 |
| Hybrid + QU + rerank | 0.985 | 0.891 | 0.981 | 0.909 | 0.888 |

Autocomplete p50 0.002 ms, p95 0.005 ms.
