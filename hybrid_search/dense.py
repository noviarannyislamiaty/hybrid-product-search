"""Dense retrieval.

Default encoder: LSA = TF-IDF (word uni/bi-grams + character 3-4-grams) reduced
with truncated SVD and L2-normalised. It is small, offline and deterministic,
and the character n-grams make it fairly tolerant of typos.

`SentenceTransformerEncoder` is an optional drop-in adapter; it is never
imported unless you ask for it, so the project runs without model downloads.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .text import tokenize


def _analyzer(text: str) -> List[str]:
    toks = tokenize(text)
    return toks + [a + "_" + b for a, b in zip(toks, toks[1:])]


class LSAEncoder:
    def __init__(self, n_components: int = 192, seed: int = 0):
        self.n_components = n_components
        self.seed = seed
        self.word = TfidfVectorizer(analyzer=_analyzer, sublinear_tf=True, min_df=1)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True, min_df=2)
        self.svd: Optional[TruncatedSVD] = None

    def _sparse(self, texts: Sequence[str], fit: bool):
        if fit:
            w = self.word.fit_transform(texts)
            c = self.char.fit_transform([t.lower() for t in texts])
        else:
            w = self.word.transform(texts)
            c = self.char.transform([t.lower() for t in texts])
        # weight word features a bit more than character features
        return hstack([w * 1.0, c * 0.7]).tocsr()

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        X = self._sparse(texts, fit=True)
        n_comp = max(2, min(self.n_components, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
        # Small matrices: multi-threaded BLAS is slower than one thread (oversubscription).
        with threadpool_limits(limits=1):
            Z = self.svd.fit_transform(X)
        return normalize(Z).astype(np.float32)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self.svd is None:
            raise RuntimeError("encoder is not fitted")
        with threadpool_limits(limits=1):
            Z = self.svd.transform(self._sparse(texts, fit=False))
        return normalize(Z).astype(np.float32)


class SentenceTransformerEncoder:  # pragma: no cover - optional dependency
    """Optional adapter: `pip install sentence-transformers` to use."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # lazy import

        self.model = SentenceTransformer(model_name)

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        return self.encode(texts)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True), dtype=np.float32)


class DenseIndex:
    def __init__(self, encoder=None):
        self.encoder = encoder or LSAEncoder()
        self.matrix: Optional[np.ndarray] = None

    def fit(self, texts: Sequence[str]) -> "DenseIndex":
        self.matrix = self.encoder.fit_transform(texts)
        return self

    def score(self, query: str) -> np.ndarray:
        q = self.encoder.encode([query])[0]
        return self.matrix @ q
