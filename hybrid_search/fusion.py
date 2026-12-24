"""Reciprocal rank fusion (Cormack, Clarke & Buettcher, 2009)."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60,
                           weights: Sequence[float] | None = None) -> List[Tuple[int, float]]:
    """Fuse ranked lists of doc ids. Score(d) = sum_i w_i / (k + rank_i(d)), rank from 1."""
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights and rankings must have the same length")
    scores: Dict[int, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
