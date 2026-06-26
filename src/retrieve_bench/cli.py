"""Command-line interface for retrieve-bench.

Exposes three subcommands:

* ``evaluate`` — run a retrieval evaluation end-to-end: load a dataset,
  construct a retriever over the corpus, score it with ``ir_measures`` metrics,
  and print a results table. With ``--bootstrap`` the output includes ± CIs.
* ``compare`` — run multiple retrievers/pipelines, score each with bootstrapped
  confidence intervals, and render a screenshot-ready ``±`` markdown comparison
  table. This is the surface the manifesto's "striking number" comes from.
* ``generate-qrels`` — reserved as a stub for a future release.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import typer

from retrieve_bench.bootstrap import evaluate_with_ci
from retrieve_bench.data import Corpus, Qrels, Queries
from retrieve_bench.datasets.notes import load_notes
from retrieve_bench.datasets.scifact import load_scifact
from retrieve_bench.evaluate import evaluate as score_retriever
from retrieve_bench.io import save_beir
from retrieve_bench.llm import LLMClient
from retrieve_bench.pipeline import Pipeline
from retrieve_bench.qrels import STYLES
from retrieve_bench.qrels import generate_qrels as generate_qrels_dataset
from retrieve_bench.results import Results
from retrieve_bench.retrievers.base import Retriever
from retrieve_bench.retrievers.bm25 import BM25Retriever
from retrieve_bench.retrievers.colbert import ColBERTSmallRetriever
from retrieve_bench.retrievers.dense import DenseRetriever
from retrieve_bench.retrievers.sira import SIRARetriever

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
#: All concrete retrievers accept ``Mapping[str, str]`` as their first positional
#: argument; the hybrid factory composes BM25 + Dense into a Pipeline (RB-008),
#: which also satisfies ``Retriever`` structurally.
RETRIEVERS: dict[str, Callable[[Mapping[str, str]], Retriever]] = {
    "bm25": BM25Retriever,
    "dense": DenseRetriever,
    "colbert": ColBERTSmallRetriever,
    "hybrid": lambda texts: Pipeline(
        [BM25Retriever(texts), DenseRetriever(texts)]
    ),
    "sira": SIRARetriever,
}

#: Default metric set — the SciFact milestone (MRR + Recall at five cutoffs).
_DEFAULT_METRICS = "RR,Recall@10,Recall@25,Recall@50,Recall@75,Recall@100"

#: Available retriever names, sorted for display in help / error messages.
_AVAILABLE_RETRIEVERS = ", ".join(sorted(RETRIEVERS))

#: Available dataset names, sorted for display.
_AVAILABLE_DATASETS = ", ".join(sorted(DATASETS))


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


def _parse_retriever_names(raw: str) -> list[str]:
    """Parse a comma-separated retriever string into a validated name list.

    Trims whitespace, rejects empty entries and duplicates.
    """
    names = [n.strip() for n in raw.split(",")]
    names = [n for n in names if n]
    if not names:
        typer.secho(
            f"No retrievers specified. "
            f"Available: {', '.join(sorted(RETRIEVERS))}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        typer.secho(
            f"Duplicate retriever(s): {', '.join(sorted(dupes))}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    return names


@app.command()
def evaluate(
    dataset: str = typer.Option(
        ...,
        "--dataset",
        "-d",
        help=f"Dataset name. Available: {_AVAILABLE_DATASETS}.",
    ),
    retriever: str = typer.Option(
        ...,
        "--retriever",
        "-r",
        help=f"Retriever name. Available: {_AVAILABLE_RETRIEVERS}.",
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
    bootstrap: int | None = typer.Option(
        None,
        "--bootstrap",
        help=(
            "If set, compute bootstrapped 95% CIs with N resamples "
            "(e.g. --bootstrap 1000). Omit for point scores only."
        ),
    ),
    seed: int = typer.Option(
        42,
        "--seed",
        help="RNG seed for bootstrap reproducibility (default: 42).",
    ),
) -> None:
    """Evaluate a retriever on a dataset and print the metric scores.

    Without ``--bootstrap``, prints point estimates. With ``--bootstrap N``,
    prints ``value ± half_width`` for each metric (95% CI via seeded
    resampling).
    """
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

    # Validate bootstrap (None = off; positive int when set)
    if bootstrap is not None and bootstrap < 1:
        typer.secho(
            f"--bootstrap must be a positive integer (got {bootstrap}).",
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

    if bootstrap is not None:
        ci_results = evaluate_with_ci(
            r,
            queries,
            qrels,
            metric_list,
            n_bootstrap=bootstrap,
            seed=seed,
        )
        typer.echo(f"{retriever} on {dataset} (bootstrap={bootstrap}, seed={seed}):")
        typer.echo(f"{'Metric':<20} {'Value':>20}")
        typer.echo(f"{'-' * 20} {'-' * 20}")
        for spec, mr in ci_results.items():
            half_width = (mr.ci_high - mr.ci_low) / 2.0
            typer.echo(f"{spec:<20} {mr.value:>10.4f} ± {half_width:.4f}")
    else:
        scores = score_retriever(r, queries, qrels, metric_list)
        typer.echo(f"{retriever} on {dataset}:")
        typer.echo(f"{'Metric':<20} {'Value':>8}")
        typer.echo(f"{'-' * 20} {'-' * 8}")
        for spec, value in scores.items():
            typer.echo(f"{spec:<20} {value:>8.4f}")


@app.command()
def compare(
    dataset: str = typer.Option(
        ...,
        "--dataset",
        "-d",
        help=f"Dataset name. Available: {_AVAILABLE_DATASETS}.",
    ),
    retrievers: str = typer.Option(
        ...,
        "--retrievers",
        "-r",
        help=f"Comma-separated retriever names. Available: {_AVAILABLE_RETRIEVERS}.",
    ),
    metrics: str = typer.Option(
        _DEFAULT_METRICS,
        "--metrics",
        "-m",
        help="Comma-separated ir_measures specs (e.g. RR,Recall@10,nDCG@10).",
    ),
    bootstrap: int = typer.Option(
        1000,
        "--bootstrap",
        help="Number of bootstrap resamples for CIs (default: 1000).",
    ),
    seed: int = typer.Option(
        42,
        "--seed",
        help="RNG seed for bootstrap reproducibility (default: 42).",
    ),
    limit: int | None = typer.Option(
        None,
        "--limit",
        "-n",
        help="Evaluate only the first N queries (smoke test). Default: all.",
    ),
) -> None:
    """Compare multiple retrievers/pipelines with bootstrapped CIs.

    Runs each retriever, scores with ``evaluate_with_ci``, and renders a
    markdown comparison table with ``±`` cells. This is the screenshot-ready
    artifact.
    """
    # Validate dataset
    if dataset not in DATASETS:
        typer.secho(
            f"Unknown dataset '{dataset}'. "
            f"Available: {', '.join(sorted(DATASETS))}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    # Parse + validate retriever names
    retriever_names = _parse_retriever_names(retrievers)
    unknown = [n for n in retriever_names if n not in RETRIEVERS]
    if unknown:
        typer.secho(
            f"Unknown retriever(s): {', '.join(unknown)}. "
            f"Available: {', '.join(sorted(RETRIEVERS))}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    # Validate bootstrap (positive int required)
    if bootstrap < 1:
        typer.secho(
            f"--bootstrap must be a positive integer (got {bootstrap}).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    typer.echo(f"Loading dataset '{dataset}'...")
    corpus, queries, qrels = DATASETS[dataset]()

    # Subset queries for smoke tests
    if limit is not None and limit < len(queries.queries):
        queries = Queries(queries=dict(list(queries.queries.items())[:limit]))

    texts = _corpus_to_texts(corpus)
    metric_list = [m.strip() for m in metrics.split(",") if m.strip()]

    typer.echo(
        f"Comparing {len(retriever_names)} retriever(s) on {dataset} "
        f"({len(queries.queries)} queries, {len(metric_list)} metric(s), "
        f"bootstrap={bootstrap}, seed={seed})...\n"
    )

    results = Results()
    for name in retriever_names:
        typer.echo(f"  Building {name}...")
        r = RETRIEVERS[name](texts)
        ci_results = evaluate_with_ci(
            r,
            queries,
            qrels,
            metric_list,
            n_bootstrap=bootstrap,
            seed=seed,
        )
        results.add(name, ci_results)

    typer.echo(results.to_markdown())


@app.command(name="generate-qrels")
def generate_qrels(
    notes_dir: str = typer.Option(
        ...,
        "--notes-dir",
        help="Directory of frontmatter'd markdown notes (searched recursively).",
    ),
    style: str = typer.Option(
        ...,
        "--style",
        help=f"Query style. Available: {', '.join(STYLES)}.",
    ),
    out: str = typer.Option(
        ...,
        "--out",
        help="Output BEIR dataset directory (corpus.jsonl + queries.jsonl + qrels/test.tsv).",
    ),
    max_words: int = typer.Option(
        256,
        "--max-words",
        help="Maximum word count per note (over-long notes are excluded). Default: 256.",
    ),
    seed: int = typer.Option(
        42,
        "--seed",
        help="RNG seed for reproducibility (recorded; cache is the real anchor).",
    ),
    cache_dir: str = typer.Option(
        "data/qrels-cache",
        "--cache-dir",
        help="Directory for the resumability JSONL cache.",
    ),
    max_overlap: float = typer.Option(
        0.3,
        "--max-overlap",
        help="Conceptual-style overlap threshold (Jaccard). Default: 0.3.",
    ),
    max_retries: int = typer.Option(
        3,
        "--max-retries",
        help="Conceptual-style regeneration attempts before skipping. Default: 3.",
    ),
) -> None:
    """Generate document-driven qrels from a notes folder.

    Loads notes via :func:`~retrieve_bench.datasets.notes.load_notes`, generates
    one query per surviving note in the chosen *style* via an LLM
    (LM Studio OpenAI-compatible endpoint, configured via ``LMSTUDIO_BASE_URL``
    / ``LMSTUDIO_MODEL`` env vars), and writes a BEIR-format dataset directory
    consumable by ``load_beir`` and the ``DATASETS`` registry.

    The run is resumable: a crash mid-corpus loses nothing. Re-running resumes
    from the JSONL cache under ``--cache-dir``.
    """
    if style not in STYLES:
        typer.secho(
            f"Unknown style {style!r}. Available: {', '.join(STYLES)}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    typer.echo(f"Loading notes from {notes_dir} (max_words={max_words})...")
    corpus = load_notes(notes_dir, max_words=max_words)
    typer.echo(f"  {len(corpus.docs)} notes loaded.")

    typer.echo(f"Generating {style} queries (seed={seed})...")
    client = LLMClient()
    result = generate_qrels_dataset(
        corpus,
        client,
        style=style,
        seed=seed,
        cache_dir=cache_dir,
        max_overlap=max_overlap,
        max_retries=max_retries,
    )
    typer.echo(
        f"  {result.n_generated} queries generated, {result.n_skipped} skipped."
    )

    typer.echo(f"Writing BEIR dataset to {out}...")
    save_beir(out, corpus, result.queries, result.qrels)
    typer.echo("Done.")


if __name__ == "__main__":
    app()
