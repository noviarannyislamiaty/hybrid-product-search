"""The search engine: ties retrieval, fusion, filtering, reranking and facets together.

Modes (each one adds a stage to the previous):
  bm25       lexical BM25 on the raw query
  dense      LSA embedding cosine on the raw query
  hybrid     RRF fusion of BM25 + dense (raw query)
  hybrid_qu  hybrid + query understanding (spelling, synonyms, parsed filters)
  full       hybrid_qu + attribute/business-rule reranking (default)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .autocomplete import Autocomplete
from .bm25 import BM25Index, top_k_from_scores
from .catalog import COLORS, Product, load_catalog
from .dense import DenseIndex
from .facets import compute_facets
from .fusion import reciprocal_rank_fusion
from .query import MATERIALS, Filters, ParsedQuery, QueryParser, SpellCorrector, SYNONYM_GROUPS
from .rerank import RerankConfig, rerank

MODES = ("bm25", "dense", "hybrid", "hybrid_qu", "full")


@dataclass
class SearchHit:
    rank: int
    id: str
    title: str
    category: str
    color: str
    material: str
    price: float
    in_stock: bool
    score: float
    explanation: dict = field(default_factory=dict)


@dataclass
class SearchResponse:
    query: str
    mode: str
    hits: List[SearchHit]
    total_candidates: int
    parsed: Optional[dict]
    facets: Dict[str, List[dict]]
    relaxed_filters: List[str]
    took_ms: float

    def ids(self) -> List[str]:
        return [h.id for h in self.hits]


class SearchEngine:
    def __init__(self, products: Sequence[Product], dense_encoder=None, candidate_depth: int = 200,
                 rrf_k: int = 60, rerank_config: RerankConfig | None = None):
        self.products = list(products)
        self.candidate_depth = candidate_depth
        self.rrf_k = rrf_k
        self.rerank_config = rerank_config or RerankConfig()
        texts = [p.search_text() for p in self.products]
        t0 = time.perf_counter()
        self.bm25 = BM25Index().fit(texts)
        self.dense = DenseIndex(dense_encoder).fit(texts)
        extra_vocab = [w for g in SYNONYM_GROUPS for w in g] + [w for c in COLORS for w in COLORS[c]]
        extra_vocab += [w for m in MATERIALS for w in m.split()] + ["stock", "under", "below", "between"]
        self.parser = QueryParser(SpellCorrector.from_texts(texts, extra_vocab))
        self.autocomplete = Autocomplete().fit(self.products)
        self.build_seconds = time.perf_counter() - t0
        self._price = np.array([p.price for p in self.products])
        self._stock = np.array([p.stock for p in self.products])
        self._color = np.array([p.color for p in self.products])
        self._material = np.array([p.material for p in self.products])
        self._id_to_doc = {p.id: i for i, p in enumerate(self.products)}

    @classmethod
    def from_csv(cls, path: Path | str, **kw) -> "SearchEngine":
        return cls(load_catalog(path), **kw)

    # ------------------------------------------------------------ filtering
    def filter_mask(self, f: Filters, drop: Sequence[str] = ()) -> np.ndarray:
        m = np.ones(len(self.products), dtype=bool)
        if f.min_price is not None and "price" not in drop:
            m &= self._price >= f.min_price
        if f.max_price is not None and "price" not in drop:
            m &= self._price <= f.max_price
        if f.in_stock and "in_stock" not in drop:
            m &= self._stock > 0
        if f.colors and "color" not in drop:
            m &= np.isin(self._color, f.colors)
        if f.materials and "material" not in drop:
            m &= np.isin(self._material, f.materials)
        return m

    # ------------------------------------------------------------ retrieval
    def _ranked(self, scores: np.ndarray, mask: Optional[np.ndarray], positive_only: bool) -> List[int]:
        s = scores.copy()
        if mask is not None:
            s[~mask] = -np.inf
        top = top_k_from_scores(s, self.candidate_depth, min_score=0.0 if positive_only else None)
        return [d for d, v in top if np.isfinite(v)]

    def search(self, query: str, k: int = 10, mode: str = "full",
               extra_filters: Optional[Filters] = None) -> SearchResponse:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
        t0 = time.perf_counter()
        parsed: Optional[ParsedQuery] = None
        relaxed: List[str] = []
        mask = None
        if mode in ("hybrid_qu", "full"):
            parsed = self.parser.parse(query)
            f = parsed.filters
            if extra_filters is not None:
                f = _merge_filters(f, extra_filters)
                parsed.filters = f
            if not f.is_empty():
                mask = self.filter_mask(f)
                # relax soft filters first if the filters leave too few products
                for field_name in ("material", "color", "in_stock", "price"):
                    if mask.sum() >= k:
                        break
                    relaxed.append(field_name)
                    mask = self.filter_mask(f, drop=relaxed)
            bm25_q = parsed.terms
            dense_q = " ".join(parsed.text.split() + [t for t, w in parsed.terms.items() if w < 1.0])
        else:
            if extra_filters is not None and not extra_filters.is_empty():
                mask = self.filter_mask(extra_filters)
            bm25_q = query
            dense_q = query

        if mode == "bm25":
            bm = self.bm25.score(bm25_q)
            fused = [(d, float(bm[d])) for d in self._ranked(bm, mask, True)]
        elif mode == "dense":
            ds = self.dense.score(dense_q)
            fused = [(d, float(ds[d])) for d in self._ranked(ds, mask, False)]
        else:
            r_bm = self._ranked(self.bm25.score(bm25_q), mask, True)
            r_de = self._ranked(self.dense.score(dense_q), mask, False)
            fused = reciprocal_rank_fusion([r_bm, r_de], k=self.rrf_k)

        explanations: Dict[int, dict] = {}
        if mode == "full":
            rr = rerank(fused[:100], self.products, parsed, self.rerank_config)
            fused = [(d, s) for d, s, _ in rr] + fused[100:]
            explanations = {d: w for d, _, w in rr}

        pool = [d for d, _ in fused]
        hits = []
        for rank, (d, s) in enumerate(fused[:k], start=1):
            p = self.products[d]
            hits.append(SearchHit(rank=rank, id=p.id, title=p.title, category=p.category, color=p.color,
                                  material=p.material, price=p.price, in_stock=p.stock > 0,
                                  score=round(float(s), 6), explanation=explanations.get(d, {})))
        facets = compute_facets(self.products, pool[:100])
        parsed_dict = None
        if parsed is not None:
            parsed_dict = {"corrected": parsed.corrected, "corrections": parsed.corrections,
                           "text": parsed.text, "expanded_terms": parsed.terms,
                           "filters": parsed.filters.to_dict(), "categories": parsed.categories}
        return SearchResponse(query=query, mode=mode, hits=hits, total_candidates=len(pool),
                              parsed=parsed_dict, facets=facets, relaxed_filters=relaxed,
                              took_ms=(time.perf_counter() - t0) * 1000)

    def ranked_ids(self, query: str, k: int = 20, mode: str = "full") -> List[str]:
        return self.search(query, k=k, mode=mode).ids()

    def suggest(self, prefix: str, k: int = 8) -> List[dict]:
        return self.autocomplete.suggest(prefix, k)

    def product(self, pid: str) -> Product:
        return self.products[self._id_to_doc[pid]]


def _merge_filters(a: Filters, b: Filters) -> Filters:
    return Filters(
        min_price=b.min_price if b.min_price is not None else a.min_price,
        max_price=b.max_price if b.max_price is not None else a.max_price,
        in_stock=a.in_stock or b.in_stock,
        colors=list(dict.fromkeys(a.colors + b.colors)),
        materials=list(dict.fromkeys(a.materials + b.materials)),
    )
