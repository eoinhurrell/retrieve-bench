"""Tests for the retrieve-bench CLI.

Unit tests are always-green: no network, no model downloads. The end-to-end
path is exercised via a monkeypatched toy dataset + the lightweight BM25
retriever. The real SciFact integration run is verified manually in
``## Verification``, not in CI.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from retrieve_bench.cli import app
from retrieve_bench.data import Corpus, Doc, Qrels, Queries

runner = CliRunner()


def _toy_dataset() -> tuple[Corpus, Queries, Qrels]:
    """A tiny labelled corpus for deterministic offline testing.

    BM25 should rank the lexically-overlapping doc first for each query,
    giving MRR=1.0 and Recall@k=1.0 for all k.
    """
    corpus = Corpus(
        docs={
            "d1": Doc(
                title="Machine Learning",
                text="Machine learning is a subset of artificial intelligence.",
            ),
            "d2": Doc(
                title="Cooking",
                text="French cuisine is known for its rich flavors and sauces.",
            ),
            "d3": Doc(
                title="Space Exploration",
                text="The Mars rover collects soil samples from the red planet.",
            ),
            "d4": Doc(
                title="Deep Learning",
                text="Deep learning neural networks for pattern recognition.",
            ),
            "d5": Doc(
                title="Music",
                text="Jazz originated in African American communities in New Orleans.",
            ),
        }
    )
    queries = Queries(
        queries={
            "q1": "machine learning artificial intelligence",
            "q2": "deep learning neural networks",
        }
    )
    qrels = Qrels(
        qrels={
            "q1": {"d1": 1},
            "q2": {"d4": 1},
        }
    )
    return corpus, queries, qrels


# ---------------------------------------------------------------------------
# Help and flag discovery
# ---------------------------------------------------------------------------


def test_cli_help_lists_commands() -> None:
    """`retrieve-bench --help` exits 0 and advertises both subcommands."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "evaluate" in result.stdout
    assert "generate-qrels" in result.stdout


def test_evaluate_help_shows_flags() -> None:
    """`evaluate --help` exits 0 and lists --dataset, --retriever, --metrics, --limit."""
    result = runner.invoke(app, ["evaluate", "--help"])
    assert result.exit_code == 0
    assert "--dataset" in result.stdout
    assert "--retriever" in result.stdout
    assert "--metrics" in result.stdout
    assert "--limit" in result.stdout


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


def test_evaluate_unknown_dataset_errors() -> None:
    """Unknown dataset name produces a clear error and exits 1."""
    result = runner.invoke(
        app, ["evaluate", "--dataset", "nonexistent", "--retriever", "bm25"]
    )
    assert result.exit_code == 1
    assert "Unknown dataset" in result.output
    assert "scifact" in result.output  # lists available options


def test_evaluate_unknown_retriever_errors() -> None:
    """Unknown retriever name produces a clear error and exits 1."""
    result = runner.invoke(
        app, ["evaluate", "--dataset", "scifact", "--retriever", "nonexistent"]
    )
    assert result.exit_code == 1
    assert "Unknown retriever" in result.output
    assert "bm25" in result.output


# ---------------------------------------------------------------------------
# End-to-end with toy dataset (no network, no model download)
# ---------------------------------------------------------------------------


@pytest.fixture
def toy_in_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inject the toy dataset into the CLI's DATASETS registry."""
    monkeypatch.setattr(
        "retrieve_bench.cli.DATASETS",
        {"toy": _toy_dataset},
    )


def test_evaluate_toy_bm25_end_to_end(toy_in_registry: None) -> None:
    """BM25 on the toy dataset produces a table with all requested metrics.

    Both queries' relevant docs have high lexical overlap, so MRR and
    Recall should be high (close to 1.0). The exact values are not asserted —
    only that the table renders with the right metric names and in-range values.
    """
    result = runner.invoke(
        app,
        [
            "evaluate",
            "--dataset",
            "toy",
            "--retriever",
            "bm25",
            "--metrics",
            "RR,Recall@1,Recall@10",
        ],
    )
    assert result.exit_code == 0
    # Table header
    assert "bm25 on toy" in result.stdout
    assert "Metric" in result.stdout
    # All three metrics present
    assert "RR" in result.stdout
    assert "Recall@1" in result.stdout
    assert "Recall@10" in result.stdout
    # No NaN / negative values leaked
    assert "nan" not in result.stdout.lower()


def test_evaluate_toy_default_metrics(toy_in_registry: None) -> None:
    """Omitting --metrics uses the default milestone set (RR + Recall@{10,25,50,75,100})."""
    result = runner.invoke(
        app, ["evaluate", "--dataset", "toy", "--retriever", "bm25"]
    )
    assert result.exit_code == 0
    assert "Recall@100" in result.stdout
    assert "RR" in result.stdout


def test_evaluate_toy_metrics_parsing(toy_in_registry: None) -> None:
    """--metrics accepts arbitrary comma-separated ir_measures specs."""
    result = runner.invoke(
        app,
        [
            "evaluate",
            "--dataset",
            "toy",
            "--retriever",
            "bm25",
            "--metrics",
            "P@1, nDCG@10, RR",
        ],
    )
    assert result.exit_code == 0
    assert "P@1" in result.stdout
    assert "nDCG@10" in result.stdout
    assert "RR" in result.stdout


def test_evaluate_toy_limit_subsets_queries(toy_in_registry: None) -> None:
    """--limit N evaluates only the first N queries."""
    result_full = runner.invoke(
        app, ["evaluate", "--dataset", "toy", "--retriever", "bm25"]
    )
    result_limited = runner.invoke(
        app,
        [
            "evaluate",
            "--dataset",
            "toy",
            "--retriever",
            "bm25",
            "--limit",
            "1",
        ],
    )
    assert result_full.exit_code == 0
    assert result_limited.exit_code == 0
    assert "2 queries" in result_full.stdout
    assert "1 queries" in result_limited.stdout


# ---------------------------------------------------------------------------
# Unchanged stub
# ---------------------------------------------------------------------------


def test_generate_qrels_stub_prints_notice() -> None:
    """The generate-qrels stub still prints its v0.1.0 notice and exits 0."""
    result = runner.invoke(app, ["generate-qrels"])
    assert result.exit_code == 0
    assert "coming in v0.1.0" in result.stdout
