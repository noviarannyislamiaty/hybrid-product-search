"""Tokenisation shared by every retriever."""
from __future__ import annotations

import re
from typing import List

STOPWORDS = frozenset(
    "a an and are as at be by for from in into is it its of on or that the this to with "
    "made features part pairs well i me my we need want looking some something".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def raw_tokens(text: str) -> List[str]:
    """Lower-cased alphanumeric tokens, no stemming, no stopword removal."""
    return _TOKEN_RE.findall(text.lower())


def stem(token: str) -> str:
    """Very small plural stemmer: good enough for a product catalogue."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ches", "shes", "xes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> List[str]:
    return [stem(t) for t in raw_tokens(text) if t not in STOPWORDS]
