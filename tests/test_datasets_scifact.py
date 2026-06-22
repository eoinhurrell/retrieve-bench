"""Tests for the SciFact dataset loader (BEIR format).

Two tiers:

* **Always-run, no network** — a constructed BEIR-layout zip exercises
  download→unzip→``load_beir``→``(Corpus, Queries, Qrels)`` with correct counts,
  binary grades, ``ir_measures``-consumable qrels, cache-hit idempotency,
  and no ``.tmp`` leak.
* **Network-dependent** — real SciFact download; skips gracefully offline.
  Asserts the known SciFact shape (5,183 docs, 300 queries, binary grades).
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from retrieve_bench.data import Corpus, Qrels, Queries
from retrieve_bench.datasets.scifact import (
    download_scifact,
    load_scifact,
)

# ---------------------------------------------------------------------------
# Fixture: construct a tiny BEIR-layout zip
# ---------------------------------------------------------------------------

_N_DOCS = 3
_N_QUERIES = 2


def _write_beir_zip(zip_path: Path) -> None:
    """Write a zip mimicking BEIR SciFact layout: ``scifact/{corpus,queries,qrels/test}``.

    Uses toy counts (3 docs, 2 queries, binary qrels) so tests are deterministic
    without the real dataset.
    """
    corpus_lines = [
        json.dumps({"_id": f"d{i}", "title": f"Doc {i}", "text": f"Abstract {i}"})
        for i in range(_N_DOCS)
    ]
    query_lines = [
        json.dumps({"_id": f"q{i}", "text": f"Claim {i}"})
        for i in range(_N_QUERIES)
    ]
    # Binary qrels: each query has 1 relevant (rel=1) + 1 irrelevant (rel=0) doc
    qrels_lines: list[str] = []
    for i in range(_N_QUERIES):
        qrels_lines.append(f"q{i}\td{i}\t1")  # relevant
        qrels_lines.append(f"q{i}\td{(i + 1) % _N_DOCS}\t0")  # irrelevant

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("scifact/corpus.jsonl", "\n".join(corpus_lines) + "\n")
        zf.writestr("scifact/queries.jsonl", "\n".join(query_lines) + "\n")
        zf.writestr("scifact/qrels/test.tsv", "\n".join(qrels_lines) + "\n")


# ---------------------------------------------------------------------------
# Always-run: download + extract (offline, file:// source)
# ---------------------------------------------------------------------------


def test_download_scifact_extracts_beir_dir(tmp_path: Path) -> None:
    """download_scifact downloads a file:// zip and extracts the scifact/ dir."""
    src_zip = tmp_path / "scifact.zip"
    _write_beir_zip(src_zip)

    cache_dir = tmp_path / "cache"
    url = src_zip.resolve().as_uri()

    dataset_dir = download_scifact(url=url, cache_dir=cache_dir)

    assert dataset_dir == cache_dir / "scifact"
    assert (dataset_dir / "corpus.jsonl").exists()
    assert (dataset_dir / "queries.jsonl").exists()
    assert (dataset_dir / "qrels" / "test.tsv").exists()


def test_download_scifact_cache_hit_idempotent(tmp_path: Path) -> None:
    """Second call returns the cached dir without re-downloading (AC2 + AC4)."""
    src_zip = tmp_path / "scifact.zip"
    _write_beir_zip(src_zip)

    cache_dir = tmp_path / "cache"
    url = src_zip.resolve().as_uri()

    # First call: downloads + extracts
    dataset_dir = download_scifact(url=url, cache_dir=cache_dir)
    assert (dataset_dir / "corpus.jsonl").exists()

    # Record mtime of corpus.jsonl; a re-download would change the extracted file
    mtime_before = (dataset_dir / "corpus.jsonl").stat().st_mtime

    # Second call: cache hit (no re-download, no re-extract)
    dataset_dir2 = download_scifact(url=url, cache_dir=cache_dir)
    assert dataset_dir2 == dataset_dir
    mtime_after = (dataset_dir / "corpus.jsonl").stat().st_mtime
    assert mtime_after == mtime_before

    # No .tmp partial files left behind
    leftovers = [p for p in cache_dir.iterdir() if p.name.startswith(".")]
    assert leftovers == []


# ---------------------------------------------------------------------------
# Always-run: load_scifact full cycle (offline, file:// source)
# ---------------------------------------------------------------------------


def test_load_scifact_returns_correct_types(tmp_path: Path) -> None:
    """load_scifact returns (Corpus, Queries, Qrels) from a fixture zip."""
    src_zip = tmp_path / "scifact.zip"
    _write_beir_zip(src_zip)

    cache_dir = tmp_path / "cache"
    url = src_zip.resolve().as_uri()

    corpus, queries, qrels = load_scifact(cache_dir=cache_dir, url=url)

    assert isinstance(corpus, Corpus)
    assert isinstance(queries, Queries)
    assert isinstance(qrels, Qrels)


def test_load_scifact_correct_counts(tmp_path: Path) -> None:
    """Corpus and Queries match the fixture's doc/query counts."""
    src_zip = tmp_path / "scifact.zip"
    _write_beir_zip(src_zip)

    corpus, queries, _ = load_scifact(
        cache_dir=tmp_path / "cache",
        url=src_zip.resolve().as_uri(),
    )

    assert len(corpus.docs) == _N_DOCS
    assert len(queries.queries) == _N_QUERIES


def test_load_scifact_binary_grades(tmp_path: Path) -> None:
    """All qrels grades are binary (0 or 1), matching SciFact's relevance schema."""
    src_zip = tmp_path / "scifact.zip"
    _write_beir_zip(src_zip)

    _, _, qrels = load_scifact(
        cache_dir=tmp_path / "cache",
        url=src_zip.resolve().as_uri(),
    )

    for qid in qrels.qrels:
        for grade in qrels.qrels[qid].values():
            assert grade in (0, 1)


def test_load_scifact_qrels_ir_measures_consumable(tmp_path: Path) -> None:
    """The loaded Qrels is consumable by ir_measures (AC5).

    A trivial retrieval run scored against the qrels yields a valid nDCG.
    """
    import ir_measures

    src_zip = tmp_path / "scifact.zip"
    _write_beir_zip(src_zip)

    _, _, qrels = load_scifact(
        cache_dir=tmp_path / "cache",
        url=src_zip.resolve().as_uri(),
    )

    # Trivial run: rank the relevant doc first
    run = {
        "q0": {"d0": 2.0, "d1": 1.0},
        "q1": {"d1": 2.0, "d2": 1.0},
    }
    measure = ir_measures.nDCG @ 10
    result = ir_measures.calc([measure], qrels.qrels, run)
    ndcg = result.aggregated[measure]

    assert isinstance(ndcg, float)
    assert 0.0 < ndcg <= 1.0


def test_load_scifact_corpus_content(tmp_path: Path) -> None:
    """Corpus docs carry title and text from the fixture."""
    src_zip = tmp_path / "scifact.zip"
    _write_beir_zip(src_zip)

    corpus, _, _ = load_scifact(
        cache_dir=tmp_path / "cache",
        url=src_zip.resolve().as_uri(),
    )

    assert corpus.docs["d0"].title == "Doc 0"
    assert corpus.docs["d0"].text == "Abstract 0"


def test_download_scifact_clear_error_on_failure(tmp_path: Path) -> None:
    """An unreachable URL fails with a clear OSError, not a silent stub (AC4)."""
    cache_dir = tmp_path / "cache"
    bad_url = "file:///nonexistent/path/to/scifact.zip"

    with pytest.raises(OSError, match="Failed to download SciFact"):
        download_scifact(url=bad_url, cache_dir=cache_dir)

    # No .tmp partial files left behind
    leftovers = [p for p in cache_dir.iterdir() if p.name.startswith(".")]
    assert leftovers == []


# ---------------------------------------------------------------------------
# Network-dependent: real SciFact download (skips offline)
# ---------------------------------------------------------------------------


def test_load_scifact_real_shape(tmp_path: Path) -> None:
    """load_scifact downloads the real SciFact dataset and verifies known shape.

    SciFact: 5,183 docs, 300 test queries, binary relevance.
    Skips gracefully when the network is unreachable.
    """
    import urllib.error

    try:
        corpus, queries, qrels = load_scifact(cache_dir=tmp_path / "scifact-cache")
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        pytest.skip(f"SciFact download failed (offline?): {exc}")

    assert len(corpus.docs) == 5183
    # queries.jsonl contains all splits (train+dev+test); qrels/test.tsv
    # defines the 300 test queries. evaluate() scores only queries with qrels.
    assert len(qrels.qrels) == 300
    for qid in qrels.qrels:
        for grade in qrels.qrels[qid].values():
            assert grade in (0, 1)
