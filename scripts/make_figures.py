"""Render demo PNGs into docs/ from docs/results.json (run run_evaluation.py first)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _path  # noqa: F401,E402
from _path import ROOT  # noqa: E402
from hybrid_search.catalog import load_catalog  # noqa: E402
from hybrid_search.engine import SearchEngine  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # validated categorical slots 1-5
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False})


def metrics_chart(res, out):
    modes = list(res["modes"])
    metrics = [("ndcg10", "nDCG@10"), ("mrr", "MRR (grade 3)"), ("recall20", "Recall@20 (grade 3)")]
    x = np.arange(len(metrics))
    w = 0.16
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, m in enumerate(modes):
        vals = [res["modes"][m][k] for k, _ in metrics]
        bars = ax.bar(x + (i - 2) * w, vals, w - 0.02, color=SERIES[i], label=res["modes"][m]["label"])
        if m in ("bm25", "full"):
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [l for _, l in metrics])
    ax.set_ylim(0, 1.08)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"Offline relevance on {res['n_queries']} self-labelled queries, {res['n_products']} synthetic products",
                 color=TEXT, loc="left")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def type_heatmap(res, out):
    modes = list(res["modes"])
    types = list(res["modes"]["bm25"]["by_type"])
    M = np.array([[res["modes"][m]["by_type"][t]["ndcg10"] for t in types] for m in modes])
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(M, cmap="Blues", vmin=0.5, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(types)), types)
    ax.set_yticks(range(len(modes)), [res["modes"][m]["label"] for m in modes])
    for i in range(len(modes)):
        for j in range(len(types)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] > 0.8 else TEXT, fontsize=9)
    ax.set_title("nDCG@10 by query type (12 queries each)", color=TEXT, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def latency_chart(res, out):
    modes = list(res["modes"])
    p50 = [res["modes"][m]["latency"]["p50_ms"] for m in modes]
    p95 = [res["modes"][m]["latency"]["p95_ms"] for m in modes]
    y = np.arange(len(modes))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(y + 0.18, p50, 0.34, color=SERIES[0], label="p50")
    ax.barh(y - 0.18, p95, 0.34, color=SERIES[1], label="p95")
    for yi, a, b in zip(y, p50, p95):
        ax.text(a + 0.05, yi + 0.18, f"{a:.2f}", va="center", fontsize=8, color=TEXT)
        ax.text(b + 0.05, yi - 0.18, f"{b:.2f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [res["modes"][m]["label"] for m in modes])
    ax.invert_yaxis()
    ax.set_xlabel("ms per query (single thread, top-20, in-process)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(p95) * 1.15)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(f"Latency over {res['modes']['bm25']['latency']['n']} timed queries per pipeline",
                 color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def demo_card(out):
    eng = SearchEngine(load_catalog(ROOT / "data" / "catalog.csv"))
    q = "bleu velvat couch under $900 in stock"
    resp = eng.search(q, k=6, mode="full")
    raw = eng.search(q, k=6, mode="bm25")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axis("off")
    y = 0.97
    ax.text(0, y, f'Query: "{q}"', fontsize=13, weight="bold", color=TEXT, transform=ax.transAxes,
            parse_math=False)
    y -= 0.07
    p = resp.parsed
    ax.text(0, y, f"corrections: {p['corrections']}   categories: {p['categories']}", fontsize=9,
            color=TEXT2, transform=ax.transAxes)
    y -= 0.05
    f = {k: v for k, v in p["filters"].items() if v not in (None, False, [])}
    ax.text(0, y, f"parsed filters: {f}", fontsize=9, color=TEXT2, transform=ax.transAxes)
    for col, title, r in ((0.0, "BM25 on raw query", raw), (0.5, "Full pipeline", resp)):
        yy = y - 0.09
        ax.text(col, yy, title, fontsize=11, weight="bold", color=TEXT, transform=ax.transAxes)
        if not r.hits:
            ax.text(col, yy - 0.07, "(no results)", fontsize=9, color=TEXT2, transform=ax.transAxes)
        for h in r.hits:
            yy -= 0.085
            stock = "in stock" if h.in_stock else "out of stock"
            ax.text(col, yy, f"{h.rank}. {h.title[:40]}", fontsize=9, color=TEXT, transform=ax.transAxes)
            ax.text(col + 0.02, yy - 0.032, f"{h.category} | {h.color}/{h.material} | ${h.price:.2f} | {stock}",
                    fontsize=7.5, color=TEXT2, transform=ax.transAxes, parse_math=False)
    facets = resp.facets
    ax.text(0, 0.04, "facets (color): " + ", ".join(f"{d['value']} {d['count']}" for d in facets["color"][:5])
            + "    price: " + ", ".join(f"{d['value']} {d['count']}" for d in facets["price"]),
            fontsize=8, color=TEXT2, transform=ax.transAxes, parse_math=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    res = json.loads((ROOT / "docs" / "results.json").read_text())
    metrics_chart(res, ROOT / "docs" / "metrics_comparison.png")
    type_heatmap(res, ROOT / "docs" / "ndcg_by_query_type.png")
    latency_chart(res, ROOT / "docs" / "latency.png")
    demo_card(ROOT / "docs" / "demo_query.png")
    print("figures written to docs/")


if __name__ == "__main__":
    main()
