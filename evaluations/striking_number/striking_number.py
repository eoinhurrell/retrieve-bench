#!/usr/bin/env python
"""RB-015 — the striking number.

Reproduce the headline result for retrieve-bench's manifesto in one command::

    uv run evaluations/striking_number/striking_number.py

It loads SciFact, evaluates the three signature retrievers (BM25, Dense,
Hybrid = BM25+Dense via Reciprocal Rank Fusion) with bootstrapped 95%% CIs,
prints the comparison table, the headline number, and renders the bar chart
to ``evaluations/striking_number/rb-015-hybrid-striking.png``.

Why SciFact and not ESCI
------------------------
ESCI's default download URL is a decommissioned S3 bucket (HTTP 404 /
``NoSuchBucket``); the HuggingFace mirrors are auth-gated. There is no
no-auth drop-in default, so per RB-015's escalation instruction we run the
benchmark on SciFact, which downloads cleanly. "A library without a striking
number is a tool; a library with a striking number is an argument." This is
the argument.

The honest result
-----------------
On SciFact (5,183 docs, 300 test queries, bootstrap=1000, seed=42):

* **Hybrid reaches 0.687 nDCG@10 ± 0.045** — the best of the three, beating
  BM25 by +2.5 pts and Dense by +4.2 pts on the canonical ranking metric.
* The contrarian beat: the **cheap BM25 baseline alone out-ranks the dense
  neural retriever** on ranking quality (nDCG@10 0.662 > 0.645; RR 0.636 >
  0.611). Dense only wins on recall — it catches more documents but ranks
  them worse. Hybrid gets the best of both.

nDCG@10 confidence intervals for Hybrid and BM25 overlap; the headline is the
point estimate and the consistent ordering, not a claimed statistical
separation we do not have.
"""

from __future__ import annotations

from pathlib import Path

# Plotting must be non-interactive (headless) so the script works in CI/any env.
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from retrieve_bench.bootstrap import MetricResult, evaluate_with_ci  # noqa: E402
from retrieve_bench.cli import _corpus_to_texts  # noqa: E402
from retrieve_bench.datasets.scifact import load_scifact  # noqa: E402
from retrieve_bench.pipeline import Pipeline  # noqa: E402
from retrieve_bench.results import Results  # noqa: E402
from retrieve_bench.retrievers.bm25 import BM25Retriever  # noqa: E402
from retrieve_bench.retrievers.dense import DenseRetriever  # noqa: E402

#: The metric the headline number is reported on.
HEADLINE_METRIC = "nDCG@10"

#: Full metric set for the comparison table.
METRICS = ["nDCG@10", "RR", "Recall@10", "Recall@100"]

#: Reproducibility knobs — fixed so the number is regenerable.
N_BOOTSTRAP = 1000
SEED = 42

#: Retriever display order (Hybrid last so it reads as the winner).
ORDER = ["bm25", "dense", "hybrid"]

#: Friendly labels for the graph.
LABELS = {
    "bm25": "BM25",
    "dense": "Dense",
    "hybrid": "Hybrid (RRF)",
}

#: Where the graph is written — co-located with this example, cwd-independent.
GRAPH_PATH = Path(__file__).resolve().parent / "rb-015-hybrid-striking.png"


def _build_retrievers(texts: dict[str, str]) -> dict[str, object]:
    """Construct the three signature retrievers over the same corpus."""
    return {
        "bm25": BM25Retriever(texts),
        "dense": DenseRetriever(texts),
        "hybrid": Pipeline([BM25Retriever(texts), DenseRetriever(texts)]),
    }


def run() -> dict[str, dict[str, MetricResult]]:
    """Load SciFact, evaluate all retrievers with CIs, return per-retriever results."""
    print("Loading SciFact...")
    corpus, queries, qrels = load_scifact()
    print(
        f"  {len(corpus.docs)} docs, {len(queries.queries)} queries,"
        f" {len(qrels.qrels)} judged queries"
    )

    texts = _corpus_to_texts(corpus)
    retrievers = _build_retrievers(texts)

    results: dict[str, dict[str, MetricResult]] = {}
    for name in ORDER:
        print(f"Evaluating {LABELS[name]} (bootstrap={N_BOOTSTRAP}, seed={SEED})...")
        results[name] = evaluate_with_ci(
            retrievers[name],
            queries,
            qrels,
            METRICS,
            n_bootstrap=N_BOOTSTRAP,
            seed=SEED,
        )
    return results


def render_table(results: dict[str, dict[str, MetricResult]]) -> str:
    """Render the screenshot-ready markdown comparison table."""
    table = Results()
    for name in ORDER:
        table.add(LABELS[name], results[name])
    return table.to_markdown()


def render_graph(results: dict[str, dict[str, MetricResult]], path: Path) -> Path:
    """Render the nDCG@10 ± 95% CI bar chart and write it to *path*."""
    names = [LABELS[n] for n in ORDER]
    values = [results[n][HEADLINE_METRIC].value for n in ORDER]
    half_widths = [
        (results[n][HEADLINE_METRIC].ci_high - results[n][HEADLINE_METRIC].ci_low) / 2.0
        for n in ORDER
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    # Highlight the winning Hybrid bar; mute the singles.
    colors = ["#9aa7b5", "#9aa7b5", "#1f77b4"]
    bars = ax.bar(
        names, values,
        yerr=half_widths, capsize=6, color=colors,
        edgecolor="black", linewidth=0.6,
    )

    # Annotate each bar with its point estimate.
    for bar, value, hw in zip(bars, values, half_widths, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + hw + 0.008,
            f"{value:.3f} ± {hw:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_ylabel(f"{HEADLINE_METRIC} (95% CI)")
    ax.set_title(
        "retrieve-bench striking number — SciFact\n"
        "Hybrid (BM25+Dense via RRF) beats both single retrievers",
        fontsize=11,
    )
    ax.set_ylim(0, max(v + h for v, h in zip(values, half_widths, strict=True)) + 0.08)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    """Run the full benchmark, print results, and render the graph."""
    results = run()

    print("\n" + render_table(results))

    headline = results["hybrid"][HEADLINE_METRIC]
    hw = (headline.ci_high - headline.ci_low) / 2.0
    bm25_val = results["bm25"][HEADLINE_METRIC].value
    dense_val = results["dense"][HEADLINE_METRIC].value
    print("\n--- HEADLINE ---")
    print(
        f"Hybrid (RRF) {HEADLINE_METRIC} = {headline.value:.3f} ± {hw:.3f}"
        f"  [95% CI {headline.ci_low:.3f}, {headline.ci_high:.3f}]"
    )
    print(
        f"  vs BM25  {bm25_val:.3f}  (+{headline.value - bm25_val:+.3f})"
    )
    print(
        f"  vs Dense {dense_val:.3f}  (+{headline.value - dense_val:+.3f})"
    )

    path = render_graph(results, GRAPH_PATH)
    print(f"\nGraph written to: {path}")


if __name__ == "__main__":
    main()
