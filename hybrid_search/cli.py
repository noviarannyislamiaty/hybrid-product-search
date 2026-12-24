"""Command-line interface.

  python -m hybrid_search.cli search "navy couch under $900" --mode full -k 5
  python -m hybrid_search.cli suggest "cast ir"
  python -m hybrid_search.cli compare "bleu rug"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .catalog import generate_catalog, load_catalog
from .engine import MODES, SearchEngine

DEFAULT_CATALOG = Path(__file__).resolve().parent.parent / "data" / "catalog.csv"


def _engine(path: str | None) -> SearchEngine:
    p = Path(path) if path else DEFAULT_CATALOG
    return SearchEngine(load_catalog(p) if p.exists() else generate_catalog())


def _print_hits(resp, out) -> None:
    for h in resp.hits:
        stock = "in stock" if h.in_stock else "OUT"
        out.write(f"{h.rank:>2}. {h.id}  {h.title:<48} {h.category:<14} ${h.price:>8.2f}  {stock}\n")


def main(argv=None, out=sys.stdout) -> int:
    ap = argparse.ArgumentParser(prog="hybrid-search")
    ap.add_argument("--catalog", default=None, help="path to catalog.csv")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--mode", choices=MODES, default="full")
    s.add_argument("--json", action="store_true")
    a = sub.add_parser("suggest")
    a.add_argument("prefix")
    a.add_argument("-k", type=int, default=8)
    c = sub.add_parser("compare", help="show top-5 for every mode")
    c.add_argument("query")
    args = ap.parse_args(argv)

    eng = _engine(args.catalog)
    if args.cmd == "search":
        resp = eng.search(args.query, k=args.k, mode=args.mode)
        if args.json:
            from dataclasses import asdict
            out.write(json.dumps(asdict(resp), indent=2) + "\n")
        else:
            if resp.parsed:
                out.write(f"parsed: {json.dumps({k: resp.parsed[k] for k in ('corrections', 'filters', 'categories')})}\n")
            _print_hits(resp, out)
            out.write(f"({resp.took_ms:.1f} ms)\n")
    elif args.cmd == "suggest":
        for sgt in eng.suggest(args.prefix, args.k):
            out.write(f"{sgt['suggestion']}  ({sgt['count']})\n")
    elif args.cmd == "compare":
        for m in MODES:
            out.write(f"== {m}\n")
            _print_hits(eng.search(args.query, k=5, mode=m), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
