"""Second-stage reranking: query/attribute agreement plus business rules.

The weights are deliberately small and explicit so a merchandiser can read
and tune them. Business terms (margin, rating, stock) should nudge order
among similarly relevant items, not override relevance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .catalog import Product
from .query import ParsedQuery


@dataclass
class RerankConfig:
    category_match: float = 0.30
    color_match: float = 0.10
    material_match: float = 0.08
    margin_boost: float = 0.04      # multiplied by margin (0..~0.55)
    rating_boost: float = 0.03      # multiplied by (rating-3)/2, clipped to [0, 1]
    out_of_stock_penalty: float = 0.25
    boost_skus: Tuple[str, ...] = ()  # merchandiser "pin" list
    pin_boost: float = 0.05


def rerank(candidates: Sequence[Tuple[int, float]], products: Sequence[Product],
           parsed: ParsedQuery | None, cfg: RerankConfig | None = None) -> List[Tuple[int, float, dict]]:
    """Return ``(doc, score, explanation)`` sorted by the new score.

    `candidates` scores are normalised by the top score so that the
    first-stage relevance lies in [0, 1] before boosts are added.
    """
    cfg = cfg or RerankConfig()
    if not candidates:
        return []
    top = max(s for _, s in candidates) or 1.0
    out = []
    for doc, s in candidates:
        p = products[doc]
        why = {"relevance": s / top}
        score = s / top
        if parsed is not None:
            if parsed.categories and p.category in parsed.categories:
                score += cfg.category_match
                why["category"] = cfg.category_match
            if parsed.filters.colors and p.color in parsed.filters.colors:
                score += cfg.color_match
                why["color"] = cfg.color_match
            if parsed.filters.materials and p.material in parsed.filters.materials:
                score += cfg.material_match
                why["material"] = cfg.material_match
        b = cfg.margin_boost * p.margin
        b += cfg.rating_boost * min(1.0, max(0.0, (p.rating - 3.0) / 2.0))
        if p.stock <= 0:
            b -= cfg.out_of_stock_penalty
        if p.id in cfg.boost_skus:
            b += cfg.pin_boost
        why["business"] = round(b, 4)
        score += b
        out.append((doc, score, why))
    out.sort(key=lambda t: (-t[1], t[0]))
    return out
