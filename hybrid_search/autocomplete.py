"""Prefix autocomplete over phrases mined from product titles.

Phrases are 1-3 word n-grams from titles (collection names excluded), ranked
by how many products contain them. Lookup is a binary search over a sorted
phrase list, so it is O(log n + matches).
"""
from __future__ import annotations

import bisect
from collections import Counter
from typing import Iterable, List, Sequence, Tuple

from .catalog import COLLECTIONS, Product
from .text import raw_tokens

_SKIP = {c.lower() for c in COLLECTIONS}


class Autocomplete:
    def __init__(self, max_ngram: int = 3, min_count: int = 1):
        self.max_ngram = max_ngram
        self.min_count = min_count
        self.phrases: List[str] = []
        self.counts: Counter = Counter()

    def fit(self, products: Sequence[Product], extra_phrases: Iterable[Tuple[str, int]] = ()) -> "Autocomplete":
        c: Counter = Counter()
        for p in products:
            toks = [t for t in raw_tokens(p.title) if t not in _SKIP]
            seen = set()
            for n in range(1, self.max_ngram + 1):
                for i in range(len(toks) - n + 1):
                    seen.add(" ".join(toks[i:i + n]))
            c.update(seen)
        for phrase, n in extra_phrases:
            c[phrase.lower()] += n
        self.counts = Counter({k: v for k, v in c.items() if v >= self.min_count})
        self.phrases = sorted(self.counts)
        return self

    def suggest(self, prefix: str, k: int = 8) -> List[dict]:
        prefix = " ".join(raw_tokens(prefix)) + (" " if prefix.endswith(" ") else "")
        if not prefix.strip():
            return []
        lo = bisect.bisect_left(self.phrases, prefix)
        hi = bisect.bisect_left(self.phrases, prefix + "\uffff")
        cands = self.phrases[lo:hi]
        # prefer longer, more specific phrases only when they are popular
        cands.sort(key=lambda p: (-self.counts[p], len(p), p))
        return [{"suggestion": p, "count": self.counts[p]} for p in cands[:k]]
