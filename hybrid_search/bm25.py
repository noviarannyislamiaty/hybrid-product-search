"""Okapi BM25 implemented from scratch on an inverted index (numpy only)."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Tuple

import numpy as np

from .text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = 0
        self.avgdl = 0.0
        self.doc_len = np.zeros(0)
        self.postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.idf: Dict[str, float] = {}

    def fit(self, docs: Iterable[str]) -> "BM25Index":
        tmp: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        lengths = []
        for doc_id, text in enumerate(docs):
            toks = tokenize(text)
            lengths.append(len(toks))
            for term, tf in Counter(toks).items():
                tmp[term].append((doc_id, tf))
        self.n_docs = len(lengths)
        self.doc_len = np.asarray(lengths, dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        for term, plist in tmp.items():
            ids = np.fromiter((d for d, _ in plist), dtype=np.int64, count=len(plist))
            tfs = np.fromiter((t for _, t in plist), dtype=np.float64, count=len(plist))
            self.postings[term] = (ids, tfs)
            df = len(plist)
            # BM25+ style non-negative idf (Lucene variant)
            self.idf[term] = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
        return self

    @property
    def vocabulary(self) -> List[str]:
        return list(self.postings)

    def score(self, query: str | Mapping[str, float]) -> np.ndarray:
        """Score every document.

        `query` is either raw text or a mapping ``term -> weight`` (already
        tokenised), which is how query expansion passes down-weighted synonyms.
        """
        if isinstance(query, str):
            weights: Dict[str, float] = {}
            for t in tokenize(query):
                weights[t] = weights.get(t, 0.0) + 1.0
        else:
            weights = dict(query)
        scores = np.zeros(self.n_docs, dtype=np.float64)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        for term, w in weights.items():
            post = self.postings.get(term)
            if post is None or w == 0:
                continue
            ids, tfs = post
            contrib = self.idf[term] * tfs * (self.k1 + 1) / (tfs + norm[ids])
            scores[ids] += w * contrib
        return scores

    def top_k(self, query, k: int = 10) -> List[Tuple[int, float]]:
        s = self.score(query)
        return top_k_from_scores(s, k)


def top_k_from_scores(scores: np.ndarray, k: int, min_score: float | None = 0.0) -> List[Tuple[int, float]]:
    if len(scores) == 0:
        return []
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    out = [(int(i), float(scores[i])) for i in idx]
    if min_score is not None:
        out = [(i, s) for i, s in out if s > min_score]
    return out
