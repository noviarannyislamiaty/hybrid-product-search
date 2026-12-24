"""Facet counts over a candidate set."""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence

from .catalog import Product

PRICE_BUCKETS = [(0, 25), (25, 50), (50, 100), (100, 250), (250, 500), (500, None)]


def price_bucket(price: float) -> str:
    for lo, hi in PRICE_BUCKETS:
        if hi is None or price < hi:
            if price >= lo:
                return f"${lo}+" if hi is None else f"${lo}-{hi}"
    return f"${PRICE_BUCKETS[-1][0]}+"


def compute_facets(products: Sequence[Product], docs: Sequence[int], top_n: int = 8) -> Dict[str, List[dict]]:
    fields = {"category": Counter(), "color": Counter(), "material": Counter(), "price": Counter(),
              "availability": Counter()}
    for d in docs:
        p = products[d]
        fields["category"][p.category] += 1
        fields["color"][p.color] += 1
        fields["material"][p.material] += 1
        fields["price"][price_bucket(p.price)] += 1
        fields["availability"]["in stock" if p.stock > 0 else "out of stock"] += 1
    out: Dict[str, List[dict]] = {}
    order = [price_bucket(lo + 0.01) for lo, _ in PRICE_BUCKETS]
    for name, c in fields.items():
        if name == "price":
            items = [(b, c[b]) for b in order if c[b]]
        else:
            items = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
        out[name] = [{"value": v, "count": n} for v, n in items]
    return out
