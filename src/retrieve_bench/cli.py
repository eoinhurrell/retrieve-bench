"""Command-line interface for retrieve-bench.

Exposes two subcommands:

* ``evaluate`` — run a retrieval evaluation end-to-end: load a dataset,
  construct a retriever over the corpus, score it with ``ir_measures`` metrics,
  and print a results table. This is the main user-facing surface.
* ``generate-qrels`` — reserved as a stub for a future release.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import typer

from retrieve_bench.data import Corpus, Qrels, Queries
from retrieve_bench.datasets.scifact import load_scifact
from retrieve_bench.evaluate import evaluate as score_retriever
from retrieve_bench.retrievers.base import Retriever
from retrieve_bench.retrievers.bm25 import BM25Retriever
from retrieve_bench.retrievers.colbert import ColBERTSmallRetriever
from retrieve_bench.retrievers.dense import DenseRetriever

app = typer.Typer(
    name="retrieve-bench",
    help="An opinionated, vendor-neutral toolkit for evaluating retrieval systems.",
    no_args_is_help=True,
)

#: Dataset name → zero-arg loader returning ``(Corpus, Queries, Qrels)``.
#: Adding a dataset is a one-line entry here.
DATASETS: dict[str, Callable[[], tuple[Corpus, Queries, Qrels]]] = {
    "scifact": load_scifact,
}

#: Retriever name → constructor taking a ``{doc_id: text}`` mapping.
#: All three retrievers accept ``Mapping[str, str]`` as their first positional
#: argument; extra params (model name, cache folder) have defaults.
RETRIEVERS: dict[str, Callable[[Mapping[str, str]], Retriever]] = {
    "bm25": BM25Retriever,
    "dense": DenseRetriever,
    "colbert": ColBERTSmallRetriever,
}

#: Default metric set — the SciFact milestone (MRR + Recall at five cutoffs).
_DEFAULT_METRICS = "RR,Recall@10,Recall@25,Recall@50,Recall@75,Recall@100"


def _corpus_to_texts(corpus: Corpus) -> dict[str, str]:
    """Flatten ``Corpus`` to the ``{doc_id: text}`` shape retrievers expect.

    Each ``Doc(title, text)`` becomes a single string: ``"{title} {text}"``
    when a title is present, or just ``text`` otherwise. This is the
    load-bearing adapter that resolves the deferred coupling between
    ``Corpus`` (RB-004) and the ``Mapping[str, str]`` retriever contract
    (RB-005). Kept inline per the roadmap's "start inline, extract on reuse"
    steer — if a second caller needs it, extract ``Corpus.texts()``.
    """
    texts: dict[str, str] = {}
    for doc_id, doc in corpus.docs.items():
        if doc.title:
            texts[doc_id] = f"{doc.title} {doc.text}".strip()
        else:
            texts[doc_id] = doc.text
    return texts


@app.command()
def evaluate(
    dataset: str = typer.Option(
        ...,
        "--dataset",
        "-d",
        help=f"Dataset name. Available: {', '.join(sorted(DATASETS))}.",
    ),
    retriever: str = typer.Option(
        ...,
        "--retriever",
        "-r",
        help=f"Retriever name. Available: {', '.join(sorted(RETRIEVERS))}.",
    ),
    metrics: str = typer.Option(
        _DEFAULT_METRICS,
        "--metrics",
        "-m",
        help="Comma-separated ir_measures specs (e.g. RR,Recall@10,nDCG@10).",
    ),
    limit: int | None = typer.Option(
        None,
        "--limit",
        "-n",
        help="Evaluate only the first N queries (smoke test). Default: all.",
    ),
) -> None:
    """Evaluate a retriever on a dataset and print the metric scores."""
    # Validate dataset
    if dataset not in DATASETS:
        typer.secho(
            f"Unknown dataset '{dataset}'. "
            f"Available: {', '.join(sorted(DATASETS))}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    # Validate retriever
    if retriever not in RETRIEVERS:
        typer.secho(
            f"Unknown retriever '{retriever}'. "
            f"Available: {', '.join(sorted(RETRIEVERS))}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    typer.echo(f"Loading dataset '{dataset}'...")
    corpus, queries, qrels = DATASETS[dataset]()

    # Subset queries for smoke tests
    if limit is not None and limit < len(queries.queries):
        queries = Queries(queries=dict(list(queries.queries.items())[:limit]))

    typer.echo(
        f"Building {retriever} retriever over {len(corpus.docs)} documents..."
    )
    texts = _corpus_to_texts(corpus)
    r = RETRIEVERS[retriever](texts)

    metric_list = [m.strip() for m in metrics.split(",") if m.strip()]

    typer.echo(
        f"Evaluating {len(queries.queries)} queries with {len(metric_list)} "
        f"metric(s)...\n"
    )

    scores = score_retriever(r, queries, qrels, metric_list)

    # Print results table
    typer.echo(f"{retriever} on {dataset}:")
    typer.echo(f"{'Metric':<20} {'Value':>8}")
    typer.echo(f"{'-' * 20} {'-' * 8}")
    for spec, value in scores.items():
        typer.echo(f"{spec:<20} {value:>8.4f}")


@app.command(name="generate-qrels")
def generate_qrels() -> None:
    """Generate relevance judgements (qrels) from a corpus."""
    typer.secho(
        "generate-qrels is coming in v0.1.0.",
        fg=typer.colors.YELLOW,
    )
    raise typer.Exit(code=0)


if __name__ == "__main__":
    app()
