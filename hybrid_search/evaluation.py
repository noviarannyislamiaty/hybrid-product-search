"""Offline evaluation: a self-constructed labelled query set and IR metrics.

Honesty note: the queries were written by the author of this project and the
graded relevance labels are derived *by rule* from each query's structured
intent (category, colour, material, style, price, stock) and the synthetic
catalogue attributes. They are not human judgements of real shoppers, so the
absolute numbers say how well each pipeline recovers the intended attributes,
not how a live store would perform.

Grades:
  3  category matches and every requested attribute/constraint matches
  2  category matches, exactly one soft attribute (colour/material/style) differs,
     hard constraints (price, stock) satisfied
  1  category matches but more attributes differ or a hard constraint is violated
  0  different category

Metrics: nDCG@10 uses all grades (gain 2^g - 1). MRR and Recall@20 count only
grade-3 items ("exact intent matches"); Recall@20 is capped, i.e. divided by
min(#grade-3 items, 20).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from statistics import mean
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .catalog import Product


@dataclass
class LabeledQuery:
    qid: str
    text: str
    qtype: str
    intent: dict


def _q(i, text, qtype, **intent):
    return LabeledQuery(qid=f"Q{i:02d}", text=text, qtype=qtype, intent=intent)


QUERIES: List[LabeledQuery] = [
    # exact: wording that appears in titles
    _q(1, "blue velvet sofa", "exact", category="sofa", color="blue", material="velvet"),
    _q(2, "oak coffee table", "exact", category="coffee table", material="oak"),
    _q(3, "wool area rug", "exact", category="rug", material="wool"),
    _q(4, "cast iron skillet", "exact", category="frying pan", material="cast iron"),
    _q(5, "ceramic table lamp", "exact", category="table lamp", material="ceramic"),
    _q(6, "linen duvet cover", "exact", category="duvet cover", material="linen"),
    _q(7, "rattan storage basket", "exact", category="storage basket", material="rattan"),
    _q(8, "brass wall mirror", "exact", category="wall mirror", material="brass"),
    _q(9, "glass vase", "exact", category="vase", material="glass"),
    _q(10, "stoneware mug", "exact", category="mug", material="stoneware"),
    _q(11, "metal bookshelf", "exact", category="bookshelf", material="metal"),
    _q(12, "velvet throw pillow", "exact", category="throw pillow", material="velvet"),
    _q(13, "bamboo bath towel", "exact", category="bath towel", material="bamboo"),
    _q(14, "leather armchair", "exact", category="armchair", material="leather"),
    _q(15, "industrial floor lamp", "exact", category="floor lamp", style="industrial"),
    # synonym / vocabulary mismatch
    _q(16, "navy couch", "synonym", category="sofa", color="blue"),
    _q(17, "grey carpet", "synonym", category="rug", color="grey"),
    _q(18, "gray linen drapes", "synonym", category="curtain", color="grey", material="linen"),
    _q(19, "green coffee cup", "synonym", category="mug", color="green"),
    _q(20, "wool throw", "synonym", category="throw blanket", material="wool"),
    _q(21, "yellow cushion", "synonym", category="throw pillow", color="yellow"),
    _q(22, "stainless steel saute pan", "synonym", category="frying pan", material="stainless steel"),
    _q(23, "oak bookcase", "synonym", category="bookshelf", material="oak"),
    _q(24, "cotton laundry hamper", "synonym", category="storage basket", material="cotton"),
    _q(25, "white comforter cover", "synonym", category="duvet cover", color="white"),
    _q(26, "red settee", "synonym", category="sofa", color="red"),
    _q(27, "standing lamp brass", "synonym", category="floor lamp", material="brass"),
    _q(28, "pink accent chair", "synonym", category="armchair", color="pink"),
    _q(29, "black work table", "synonym", category="desk", color="black"),
    _q(30, "beige jute carpet", "synonym", category="rug", color="beige", material="jute"),
    # typos
    _q(31, "velvat sofa", "typo", category="sofa", material="velvet"),
    _q(32, "cofee table marbel", "typo", category="coffee table", material="marble"),
    _q(33, "scented candel", "typo", category="scented candle"),
    _q(34, "linnen curtian", "typo", category="curtain", material="linen"),
    _q(35, "porcelin dinner plate", "typo", category="dinner plate", material="porcelain"),
    _q(36, "bleu rug", "typo", category="rug", color="blue"),
    _q(37, "wal clock oak", "typo", category="wall clock", material="oak"),
    _q(38, "knive set", "typo", category="knife set"),
    _q(39, "rattn armchiar", "typo", category="armchair", material="rattan"),
    _q(40, "fleese throw blanket", "typo", category="throw blanket", material="fleece"),
    # parsed filters (price / stock / colour)
    _q(41, "sofa under $600", "filter", category="sofa", max_price=600),
    _q(42, "rug under $100 in stock", "filter", category="rug", max_price=100, in_stock=True),
    _q(43, "green table lamp under $50", "filter", category="table lamp", color="green", max_price=50),
    _q(44, "mug in stock", "filter", category="mug", in_stock=True),
    _q(45, "desk between $200 and $400", "filter", category="desk", min_price=200, max_price=400),
    _q(46, "bed frame over $700", "filter", category="bed frame", min_price=700),
    _q(47, "white bath towel under $30 in stock", "filter", category="bath towel", color="white",
       max_price=30, in_stock=True),
    _q(48, "black floor lamp under $100", "filter", category="floor lamp", color="black", max_price=100),
    _q(49, "dining chair in stock under $120", "filter", category="dining chair", in_stock=True,
       max_price=120),
    _q(50, "terracotta vase under $40", "filter", category="vase", color="red", max_price=40),
    # descriptive / mixed
    _q(51, "cozy wool blanket for the couch", "descriptive", category="throw blanket", material="wool"),
    _q(52, "pillow for my navy sofa", "descriptive", category="throw pillow", color="blue"),
    _q(53, "scandinavian dining chair oak", "descriptive", category="dining chair", style="scandinavian",
       material="oak"),
    _q(54, "boho rattan mirror for hallway", "descriptive", category="wall mirror", style="boho",
       material="rattan"),
    _q(55, "minimalist white desk for home office", "descriptive", category="desk", style="minimalist",
       color="white"),
    _q(56, "rustic farmhouse wall clock", "descriptive", category="wall clock", style="farmhouse"),
    _q(57, "non stick pan for induction", "descriptive", category="frying pan"),
    _q(58, "soft cotton sheets cover for bed", "descriptive", category="duvet cover", material="cotton"),
    _q(59, "bedside lamp with fabric shade", "descriptive", category="table lamp"),
    _q(60, "coastal blue curtains for bedroom", "descriptive", category="curtain", style="coastal",
       color="blue"),
]


def grade(product: Product, intent: dict) -> int:
    cats = intent["category"]
    cats = [cats] if isinstance(cats, str) else list(cats)
    if product.category not in cats:
        return 0
    misses = 0
    for attr in ("color", "material", "style"):
        want = intent.get(attr)
        if want is not None and getattr(product, attr) != want:
            misses += 1
    hard_ok = True
    if intent.get("max_price") is not None and product.price > intent["max_price"]:
        hard_ok = False
    if intent.get("min_price") is not None and product.price < intent["min_price"]:
        hard_ok = False
    if intent.get("in_stock") and product.stock <= 0:
        hard_ok = False
    if not hard_ok:
        return 1
    if misses == 0:
        return 3
    if misses == 1:
        return 2
    return 1


def build_qrels(products: Sequence[Product], queries: Sequence[LabeledQuery] = QUERIES) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = {}
    for q in queries:
        rels = {}
        for p in products:
            g = grade(p, q.intent)
            if g > 0:
                rels[p.id] = g
        qrels[q.qid] = rels
    return qrels


# ------------------------------------------------------------------ metrics
def dcg(gains: Sequence[float]) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked: Sequence[str], rels: Dict[str, int], k: int = 10) -> float:
    gains = [rels.get(d, 0) for d in ranked[:k]]
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else 0.0


def mrr(ranked: Sequence[str], rels: Dict[str, int], threshold: int = 3) -> float:
    for i, d in enumerate(ranked, start=1):
        if rels.get(d, 0) >= threshold:
            return 1.0 / i
    return 0.0


def recall_at_k(ranked: Sequence[str], rels: Dict[str, int], k: int = 20, threshold: int = 3,
                capped: bool = True) -> float:
    """Recall of items with grade >= threshold. If `capped`, the denominator is
    min(#relevant, k) so a perfect top-k scores 1.0 even when >k items are relevant."""
    relevant = {d for d, g in rels.items() if g >= threshold}
    if not relevant:
        return 0.0
    hit = sum(1 for d in ranked[:k] if d in relevant)
    denom = min(len(relevant), k) if capped else len(relevant)
    return hit / denom


@dataclass
class EvalResult:
    mode: str
    ndcg10: float
    mrr: float
    recall20: float
    per_query: List[dict] = field(default_factory=list)

    def by_type(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, list]] = {}
        for r in self.per_query:
            d = out.setdefault(r["qtype"], {"ndcg10": [], "mrr": [], "recall20": []})
            for m in ("ndcg10", "mrr", "recall20"):
                d[m].append(r[m])
        return {t: {m: float(mean(v)) for m, v in d.items()} for t, d in out.items()}


def evaluate(rank_fn: Callable[[str], List[str]], qrels: Dict[str, Dict[str, int]],
             queries: Sequence[LabeledQuery] = QUERIES, mode: str = "") -> EvalResult:
    rows = []
    for q in queries:
        ranked = rank_fn(q.text)
        rels = qrels[q.qid]
        rows.append({"qid": q.qid, "query": q.text, "qtype": q.qtype,
                     "ndcg10": ndcg_at_k(ranked, rels, 10), "mrr": mrr(ranked, rels),
                     "recall20": recall_at_k(ranked, rels, 20)})
    return EvalResult(mode=mode, ndcg10=float(mean(r["ndcg10"] for r in rows)),
                      mrr=float(mean(r["mrr"] for r in rows)),
                      recall20=float(mean(r["recall20"] for r in rows)), per_query=rows)


def latency_benchmark(search_fn: Callable[[str], object], queries: Sequence[str], repeats: int = 5,
                      warmup: int = 1) -> Dict[str, float]:
    for _ in range(warmup):
        for q in queries:
            search_fn(q)
    times = []
    for _ in range(repeats):
        for q in queries:
            t0 = time.perf_counter()
            search_fn(q)
            times.append((time.perf_counter() - t0) * 1000)
    arr = np.asarray(times)
    return {"p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)),
            "mean_ms": float(arr.mean()), "n": int(arr.size), "qps_single_thread": float(1000 / arr.mean())}
