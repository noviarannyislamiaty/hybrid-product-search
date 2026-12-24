"""Query understanding: spelling correction, synonym expansion, filter parsing,
and category detection."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .catalog import CATEGORIES, COLORS
from .text import STOPWORDS, raw_tokens, stem, tokenize


def edit_distance(a: str, b: str, max_dist: Optional[int] = None) -> int:
    """Optimal-string-alignment (Damerau-Levenshtein) distance.

    Adjacent transpositions cost 1. If `max_dist` is given, returns
    ``max_dist + 1`` as soon as the distance is known to exceed it.
    """
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if max_dist is not None and abs(la - lb) > max_dist:
        return max_dist + 1
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        row_min = cur[0]
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if (prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2]
                    and a[i - 2] == b[j - 1]):
                cur[j] = min(cur[j], prev2[j - 2] + 1)
            row_min = min(row_min, cur[j])
        if max_dist is not None and row_min > max_dist:
            return max_dist + 1
        prev2, prev = prev, cur
    return prev[lb]


class SpellCorrector:
    """Corrects out-of-vocabulary tokens to the closest frequent catalogue word."""

    def __init__(self, vocabulary: Counter, min_len: int = 3):
        self.freq = vocabulary
        self.min_len = min_len
        self.by_len: Dict[int, List[str]] = defaultdict(list)
        for w in vocabulary:
            self.by_len[len(w)].append(w)

    @classmethod
    def from_texts(cls, texts: Iterable[str], extra: Iterable[str] = ()) -> "SpellCorrector":
        c: Counter = Counter()
        for t in texts:
            c.update(w for w in raw_tokens(t) if w.isalpha())
        for w in extra:
            c[w] += 1
        return cls(c)

    def correct_token(self, tok: str) -> str:
        if tok in self.freq or len(tok) < self.min_len or not tok.isalpha() or tok in STOPWORDS:
            return tok
        if stem(tok) in self.freq:
            return tok
        max_d = 1 if len(tok) <= 4 else 2
        best: Tuple[int, int, str] | None = None
        for L in range(len(tok) - max_d, len(tok) + max_d + 1):
            for cand in self.by_len.get(L, ()):
                d = edit_distance(tok, cand, max_d)
                if d <= max_d:
                    key = (d, -self.freq[cand], cand)
                    if best is None or key < best:
                        best = key
        return best[2] if best else tok

    def correct(self, text: str) -> Tuple[str, Dict[str, str]]:
        toks = raw_tokens(text)
        out, changes = [], {}
        for t in toks:
            c = self.correct_token(t)
            if c != t:
                changes[t] = c
            out.append(c)
        return " ".join(out), changes


# ---------------------------------------------------------------- synonyms
SYNONYM_GROUPS: List[Set[str]] = [
    {"sofa", "couch", "settee"},
    {"rug", "carpet"},
    {"curtain", "drape", "panel"},
    {"lamp", "light"},
    {"mug", "cup"},
    {"blanket", "throw"},
    {"pillow", "cushion"},
    {"pan", "skillet"},
    {"bookshelf", "bookcase", "shelving"},
    {"basket", "bin", "hamper"},
    {"comforter", "duvet"},
    {"desk", "table"},
    {"plate", "dish"},
    {"armchair", "chair"},
]
# colour shades are synonyms of their canonical colour (gray/grey too)
for canon, shades in COLORS.items():
    SYNONYM_GROUPS.append(set(shades))
SYNONYM_GROUPS.append({"grey", "gray"})


def _build_synonym_map() -> Dict[str, Set[str]]:
    m: Dict[str, Set[str]] = defaultdict(set)
    for group in SYNONYM_GROUPS:
        stems = {stem(w) for w in group}
        for w in stems:
            m[w] |= stems - {w}
    return m


SYNONYMS = _build_synonym_map()


def expand_terms(tokens: List[str], weight: float = 0.5) -> Dict[str, float]:
    """Return ``term -> weight``: original terms 1.0, synonyms `weight`."""
    out: Dict[str, float] = {}
    for t in tokens:
        out[t] = max(out.get(t, 0.0), 1.0)
    for t in tokens:
        for s in SYNONYMS.get(t, ()):
            if s not in out:
                out[s] = weight
    return out


# ---------------------------------------------------------------- filters
SHADE_TO_COLOR = {s: c for c, shades in COLORS.items() for s in shades}
SHADE_TO_COLOR["gray"] = "grey"
MATERIALS = sorted({m for cfg in CATEGORIES.values() for m in cfg["materials"]}, key=len, reverse=True)

_NUM = r"\$?\s*(\d+(?:\.\d+)?)"
_RANGE_RES = [
    re.compile(r"\bbetween\s+" + _NUM + r"\s*(?:and|to|-)\s*" + _NUM),
    re.compile(r"\$\s*(\d+(?:\.\d+)?)\s*(?:-|to)\s*\$?\s*(\d+(?:\.\d+)?)"),
]
_MAX_RE = re.compile(r"\b(?:under|below|less than|cheaper than|max|up to|no more than)\s+" + _NUM)
_MIN_RE = re.compile(r"\b(?:over|above|more than|at least|min|from)\s+" + _NUM)
_STOCK_RE = re.compile(r"\b(?:in[- ]stock|available now|ships now|available)\b")


@dataclass
class Filters:
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    in_stock: bool = False
    colors: List[str] = field(default_factory=list)
    materials: List[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return (self.min_price is None and self.max_price is None and not self.in_stock
                and not self.colors and not self.materials)

    def to_dict(self) -> dict:
        return {"min_price": self.min_price, "max_price": self.max_price, "in_stock": self.in_stock,
                "colors": self.colors, "materials": self.materials}


@dataclass
class ParsedQuery:
    original: str
    corrected: str
    text: str                     # corrected text with price/stock phrases removed
    terms: Dict[str, float]       # expanded weighted BM25 terms
    filters: Filters
    categories: List[str]
    corrections: Dict[str, str]

    @property
    def expanded_text(self) -> str:
        return " ".join(self.terms)


def parse_filters(text: str) -> Tuple[Filters, str]:
    """Extract structured filters; return them and the text with price/stock phrases removed."""
    f = Filters()
    t = text.lower()
    for rx in _RANGE_RES:
        m = rx.search(t)
        if m:
            a, b = float(m.group(1)), float(m.group(2))
            f.min_price, f.max_price = min(a, b), max(a, b)
            t = t[: m.start()] + " " + t[m.end():]
            break
    m = _MAX_RE.search(t)
    if m:
        f.max_price = float(m.group(1))
        t = t[: m.start()] + " " + t[m.end():]
    m = _MIN_RE.search(t)
    if m:
        f.min_price = float(m.group(1))
        t = t[: m.start()] + " " + t[m.end():]
    if _STOCK_RE.search(t):
        f.in_stock = True
        t = _STOCK_RE.sub(" ", t)
    t = t.replace("$", " ")
    norm = " " + " ".join(raw_tokens(t)) + " "
    for mat in MATERIALS:
        if f" {mat} " in norm and mat not in f.materials:
            f.materials.append(mat)
    for tok in raw_tokens(t):
        c = SHADE_TO_COLOR.get(tok)
        if c and c not in f.colors:
            f.colors.append(c)
    return f, " ".join(raw_tokens(t))


_GENERIC_HEADS = {"set", "unit", "block"}


def _category_lexicon():
    phrases: Dict[Tuple[str, ...], Set[str]] = defaultdict(set)
    for cat, cfg in CATEGORIES.items():
        for noun in cfg["nouns"] + [cat]:
            toks = tuple(tokenize(noun))
            phrases[toks].add(cat)
            if toks[-1] not in _GENERIC_HEADS:
                phrases[(toks[-1],)].add(cat)  # head noun, e.g. "lamp"
    return phrases


CATEGORY_PHRASES = _category_lexicon()


def detect_categories(tokens: List[str]) -> List[str]:
    """Longest-phrase-first category detection with synonym fallback."""
    n = len(tokens)
    found: List[str] = []
    i = 0
    while i < n:
        matched = False
        for L in (3, 2, 1):
            if i + L > n:
                continue
            key = tuple(tokens[i:i + L])
            cats = CATEGORY_PHRASES.get(key)
            if cats is None and L == 1:
                # try synonyms of a single head noun
                for s in SYNONYMS.get(tokens[i], ()):
                    cats = CATEGORY_PHRASES.get((s,))
                    if cats:
                        break
            if cats:
                if L > 1 or not found:
                    for c in sorted(cats):
                        if c not in found:
                            found.append(c)
                i += L
                matched = True
                break
        if not matched:
            i += 1
    return found


class QueryParser:
    def __init__(self, spell: SpellCorrector, synonym_weight: float = 0.5):
        self.spell = spell
        self.synonym_weight = synonym_weight

    def parse(self, query: str) -> ParsedQuery:
        corrected, changes = self.spell.correct(query)
        # keep $ signs / numbers for filter parsing: re-apply corrections on original string
        lowered = query.lower()
        for wrong, right in changes.items():
            lowered = re.sub(rf"\b{re.escape(wrong)}\b", right, lowered)
        filters, text = parse_filters(lowered)
        toks = tokenize(text)
        terms = expand_terms(toks, self.synonym_weight)
        cats = detect_categories(toks)
        return ParsedQuery(original=query, corrected=corrected, text=text, terms=terms,
                           filters=filters, categories=cats, corrections=changes)
