"""Tests for the retrieve-bench CLI.

Unit tests are always-green: no network, no model downloads. The end-to-end
path is exercised via a monkeypatched toy dataset + the lightweight BM25
retriever. The real SciFact integration run is verified manually in
``## Verification``, not in CI.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import typer
from typer.core import TyperGroup
from typer.testing import CliRunner

from retrieve_bench.cli import app
from retrieve_bench.data import Corpus, Doc, Qrels, Queries

runner = CliRunner()


def _subcommand_long_flags(name: str) -> set[str]:
    """Long-form option strings (``--flag``) a subcommand declares.

    Resolved from the Click parameter model via ``typer.main.get_command``
    rather than rendered ``--help`` text: Rich truncates option tokens to fit
    the detected terminal width (``--dataset`` -> ``--data…``), which makes
    substring assertions on rendered help flaky in non-TTY / narrow-width
    environments (notably the GitHub Actions runner). The parameter model is
    the authoritative CLI surface and is width- and version-independent.
    """
    click_cmd = typer.main.get_command(app)
    assert isinstance(click_cmd, TyperGroup), "root command must be a TyperGroup"
    sub = click_cmd.commands[name]
    return {opt for param in sub.params for opt in param.opts if opt.startswith("--")}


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
    """`retrieve-bench --help` exits 0 and advertises all subcommands."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "evaluate" in result.stdout
    assert "compare" in result.stdout
    assert "generate-qrels" in result.stdout


def test_evaluate_help_shows_flags() -> None:
    """`evaluate --help` exits 0 and declares the expected flags."""
    result = runner.invoke(app, ["evaluate", "--help"])
    assert result.exit_code == 0
    flags = _subcommand_long_flags("evaluate")
    assert "--dataset" in flags
    assert "--retriever" in flags
    assert "--metrics" in flags
    assert "--limit" in flags
    assert "--bootstrap" in flags


def test_compare_help_shows_flags() -> None:
    """`compare --help` exits 0 and declares the expected flags."""
    result = runner.invoke(app, ["compare", "--help"])
    assert result.exit_code == 0
    flags = _subcommand_long_flags("compare")
    assert "--dataset" in flags
    assert "--retrievers" in flags
    assert "--metrics" in flags
    assert "--bootstrap" in flags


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
    assert "notes-keyword" in result.output  # RB-023: notes datasets listed
    assert "notes-conceptual" in result.output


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
# compare subcommand — validation
# ---------------------------------------------------------------------------


def test_compare_unknown_dataset_errors(toy_in_registry: None) -> None:
    """Unknown dataset name produces a clear error and exits 1."""
    result = runner.invoke(
        app, ["compare", "--dataset", "nonexistent", "--retrievers", "bm25"]
    )
    assert result.exit_code == 1
    assert "Unknown dataset" in result.output
    assert "toy" in result.output


def test_compare_unknown_retriever_errors(toy_in_registry: None) -> None:
    """Unknown retriever name produces a clear error and exits 1."""
    result = runner.invoke(
        app, ["compare", "--dataset", "toy", "--retrievers", "bm25,nonexistent"]
    )
    assert result.exit_code == 1
    assert "Unknown retriever" in result.output
    assert "bm25" in result.output


# ---------------------------------------------------------------------------
# compare subcommand — end-to-end with toy dataset (no network, no model)
# ---------------------------------------------------------------------------


def test_compare_toy_bm25_renders_pm_ci_cells(toy_in_registry: None) -> None:
    """`compare` on the toy dataset renders a markdown table with `±` cells.

    BM25 on the toy corpus ranks relevant docs first (high lexical overlap),
    so all metrics should be in [0, 1]. The key assertion: the output contains
    a `±` character in a data cell, proving the CI path is wired.
    """
    result = runner.invoke(
        app,
        [
            "compare",
            "--dataset",
            "toy",
            "--retrievers",
            "bm25",
            "--metrics",
            "RR,Recall@10",
            "--bootstrap",
            "50",
        ],
    )
    assert result.exit_code == 0
    # Markdown table header + separator
    assert "| Pipeline" in result.stdout
    assert "| ---" in result.stdout
    # Metric columns present
    assert "RR" in result.stdout
    assert "Recall@10" in result.stdout
    # The ± character is present in a data cell
    assert "±" in result.stdout
    # No NaN leaked
    assert "nan" not in result.stdout.lower()


def test_compare_toy_multiple_retrievers(toy_in_registry: None) -> None:
    """`compare` with bm25,hybrid renders multiple pipeline rows.

    Both rows appear in the markdown table, each with `±` cells.
    """
    result = runner.invoke(
        app,
        [
            "compare",
            "--dataset",
            "toy",
            "--retrievers",
            "bm25,hybrid",
            "--metrics",
            "RR",
            "--bootstrap",
            "50",
        ],
    )
    assert result.exit_code == 0
    assert "| bm25" in result.stdout
    assert "| hybrid" in result.stdout
    # Both rows have ± cells (count occurrences: at least 2)
    assert result.stdout.count("±") >= 2


# ---------------------------------------------------------------------------
# Bootstrap validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_bootstrap", [0, -1])
def test_evaluate_rejects_nonpositive_bootstrap(bad_bootstrap: int) -> None:
    """`evaluate --bootstrap 0` and `-1` exit 1 with a clear message, never reaching numpy."""
    result = runner.invoke(
        app,
        [
            "evaluate",
            "--dataset",
            "scifact",
            "--retriever",
            "bm25",
            "--bootstrap",
            str(bad_bootstrap),
        ],
    )
    assert result.exit_code == 1
    assert "must be a positive integer" in result.output
    assert str(bad_bootstrap) in result.output


@pytest.mark.parametrize("bad_bootstrap", [0, -1])
def test_compare_rejects_nonpositive_bootstrap(bad_bootstrap: int) -> None:
    """`compare --bootstrap 0` and `-1` exit 1 with a clear message, never reaching numpy."""
    result = runner.invoke(
        app,
        [
            "compare",
            "--dataset",
            "scifact",
            "--retrievers",
            "bm25",
            "--bootstrap",
            str(bad_bootstrap),
        ],
    )
    assert result.exit_code == 1
    assert "must be a positive integer" in result.output
    assert str(bad_bootstrap) in result.output


# ---------------------------------------------------------------------------
# evaluate --bootstrap path
# ---------------------------------------------------------------------------


def test_evaluate_bootstrap_shows_pm_ci(toy_in_registry: None) -> None:
    """`evaluate --bootstrap N` prints point scores with `±` CIs.

    Without --bootstrap, output has no ±; with it, ± appears.
    """
    result_no_ci = runner.invoke(
        app, ["evaluate", "--dataset", "toy", "--retriever", "bm25"]
    )
    result_ci = runner.invoke(
        app,
        [
            "evaluate",
            "--dataset",
            "toy",
            "--retriever",
            "bm25",
            "--bootstrap",
            "50",
        ],
    )
    assert result_no_ci.exit_code == 0
    assert result_ci.exit_code == 0
    # Without bootstrap: no ± character
    assert "±" not in result_no_ci.stdout
    # With bootstrap: ± appears
    assert "±" in result_ci.stdout
    # Both have the metric
    assert "RR" in result_no_ci.stdout
    assert "RR" in result_ci.stdout


# ---------------------------------------------------------------------------
# generate-qrels subcommand
# ---------------------------------------------------------------------------


def test_generate_qrels_help_flags() -> None:
    """`generate-qrels --help` shows the expected long flags."""
    flags = _subcommand_long_flags("generate-qrels")
    for expected in ("--notes-dir", "--style", "--out", "--max-words", "--seed"):
        assert expected in flags, f"{expected} missing from generate-qrels flags"


def test_generate_qrels_unknown_style_errors(tmp_path: Path) -> None:
    """`generate-qrels --style bogus` exits 1 with a clear error."""
    result = runner.invoke(
        app,
        [
            "generate-qrels",
            "--notes-dir",
            str(tmp_path),
            "--style",
            "bogus",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 1
    assert "Unknown style" in result.output


def test_generate_qrels_produces_loadable_beir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`generate-qrels` with a canned LLM produces a BEIR dir loadable by load_beir."""
    from retrieve_bench.io import load_beir
    from retrieve_bench.llm import LLMClient

    # Create a tiny notes fixture.
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    for i in range(3):
        note = (
            f"---\n"
            f"id: 2026010100000{i}\n"
            f"title: Test note {i}\n"
            f"tags:\n"
            f"  - test\n"
            f"---\n\n"
            f"# Test note {i}\n"
            f"This is test note number {i} about systems thinking.\n"
        )
        (notes_dir / f"note{i}.md").write_text(note, encoding="utf-8")

    out_dir = tmp_path / "dataset"
    cache_dir = tmp_path / "cache"

    # Monkeypatch LLMClient.generate_query to return a canned query (no network).
    def _canned_generate_query(self: LLMClient, prompt_template: str, text: str) -> str:
        return f"canned query {text[:10]}"

    monkeypatch.setattr(LLMClient, "generate_query", _canned_generate_query)

    result = runner.invoke(
        app,
        [
            "generate-qrels",
            "--notes-dir",
            str(notes_dir),
            "--style",
            "keyword",
            "--out",
            str(out_dir),
            "--max-words",
            "256",
            "--seed",
            "42",
            "--cache-dir",
            str(cache_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "queries generated" in result.output

    # Output BEIR dir round-trips.
    corpus, queries, qrels = load_beir(out_dir)
    assert len(corpus.docs) == 3
    assert len(queries.queries) == 3
    assert len(qrels.qrels) == 3
    # Each qrel points at its source doc.
    for _qid, rel in qrels.qrels.items():
        assert len(rel) == 1
        doc_id = list(rel.keys())[0]
        assert rel[doc_id] == 1


# ---------------------------------------------------------------------------
# RB-023: notes dataset registry entries
# ---------------------------------------------------------------------------

_NOTES_DATASETS = ["notes-keyword", "notes-paraphrase", "notes-conceptual"]


def test_notes_datasets_registered() -> None:
    """The three notes datasets resolve in the DATASETS registry (RB-023)."""
    from retrieve_bench.cli import DATASETS

    for name in _NOTES_DATASETS:
        assert name in DATASETS, f"{name} missing from DATASETS registry"


def test_notes_datasets_use_env_data_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """RETRIEVE_BENCH_DATA overrides the data root path for notes datasets.

    The module-level ``_data_root`` is bound at import time from the env var,
    so we monkeypatch it (simulating the env var being set before import) and
    monkeypatch ``load_beir`` to capture the path each lambda passes. This
    verifies the lambdas route through ``_data_root / <name>``.
    """
    import retrieve_bench.cli as cli_mod

    fake_root = tmp_path / "custom-data"
    monkeypatch.setattr(cli_mod, "_data_root", fake_root)

    captured: list[Path] = []

    def _fake_load_beir(directory: Path) -> tuple[Corpus, Queries, Qrels]:
        captured.append(directory)
        return Corpus(docs={}), Queries(queries={}), Qrels(qrels={})

    monkeypatch.setattr(cli_mod, "load_beir", _fake_load_beir)

    for name in _NOTES_DATASETS:
        cli_mod.DATASETS[name]()

    assert captured == [fake_root / n for n in _NOTES_DATASETS]


def test_notes_datasets_load_toy_beir_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A notes dataset lambda loads a real BEIR dir under the data root (RB-023)."""
    from retrieve_bench.io import load_beir, save_beir

    # Build a 1-doc BEIR dir under a data root matching the notes-conceptual name.
    corpus = Corpus(docs={"d1": Doc(title="Test", text="A test note about systems.")})
    queries = Queries(queries={"q1": "systems thinking"})
    qrels = Qrels(qrels={"q1": {"d1": 1}})

    data_root = tmp_path / "datasets"
    save_beir(data_root / "notes-conceptual", corpus, queries, qrels)

    import retrieve_bench.cli as cli_mod

    monkeypatch.setattr(cli_mod, "_data_root", data_root)

    loaded_corpus, loaded_queries, loaded_qrels = cli_mod.DATASETS["notes-conceptual"]()
    assert loaded_corpus == corpus
    assert loaded_queries == queries
    assert loaded_qrels == qrels
    # Sanity: load_beir (the real one) agrees.
    assert load_beir(data_root / "notes-conceptual") == (
        loaded_corpus,
        loaded_queries,
        loaded_qrels,
    )
