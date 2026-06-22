"""Tests for the ESCI dataset loader.

Three tiers:

* **Always-run, no deps** — grade mapping (T1) and row-parser (T1).
* **Always-run, pyarrow** — local parquet fixture round-trip (T2).
* **Always-run, ir_measures** — eval-readiness proof (T3).
* **Network-dependent** — real ESCI download + cache (T3, skips offline).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from retrieve_bench.data import Corpus, Qrels, Queries
from retrieve_bench.datasets.esci import (
    _build_from_example_rows,
    download_esci,
    esci_label_to_grade,
    load_esci,
    load_esci_subset,
)

# ---------------------------------------------------------------------------
# T1 — grade mapping (always runs, no deps)
# ---------------------------------------------------------------------------


def test_esci_label_to_grade_maps_all_four_labels() -> None:
    """E/S/C/I map to 3/2/1/0 (Exact/Substitute/Complement/Irrelevant)."""
    assert esci_label_to_grade("E") == 3
    assert esci_label_to_grade("S") == 2
    assert esci_label_to_grade("C") == 1
    assert esci_label_to_grade("I") == 0


def test_esci_label_to_grade_rejects_unknown_label() -> None:
    """An unknown grade label fails loudly (KeyError), not silently maps to 0."""
    with pytest.raises(KeyError):
        esci_label_to_grade("X")


# ---------------------------------------------------------------------------
# T1 — row parser (always runs, no deps)
# ---------------------------------------------------------------------------


def _fixture_rows() -> list[dict[str, Any]]:
    """Four example rows exercising all four ESCI labels across two queries."""
    return [
        {
            "query": "laptop stand",
            "product_id": "B001",
            "product_title": "Alu Stand",
            "esci_label": "E",
        },
        {
            "query": "laptop stand",
            "product_id": "B002",
            "product_title": "Foldable Stand",
            "esci_label": "S",
        },
        {
            "query": "laptop stand",
            "product_id": "B003",
            "product_title": "Desk Lamp",
            "esci_label": "I",
        },
        {
            "query": "usb cable",
            "product_id": "B004",
            "product_title": "USB-C Cable",
            "esci_label": "C",
        },
    ]


def test_build_from_example_rows_maps_grades_intact() -> None:
    """Grades are preserved through parsing: E→3, S→2, I→0, C→1."""
    corpus, queries, qrels = _build_from_example_rows(_fixture_rows())

    # qid "0" = first-seen query "laptop stand"
    assert qrels.qrels["0"]["B001"] == 3  # E
    assert qrels.qrels["0"]["B002"] == 2  # S
    assert qrels.qrels["0"]["B003"] == 0  # I
    # qid "1" = second-seen query "usb cable"
    assert qrels.qrels["1"]["B004"] == 1  # C


def test_build_from_example_rows_shape() -> None:
    """Qrels has the exact dict[str, dict[str, int]] shape ir_measures expects."""
    corpus, queries, qrels = _build_from_example_rows(_fixture_rows())

    assert isinstance(corpus, Corpus)
    assert isinstance(queries, Queries)
    assert isinstance(qrels, Qrels)
    # 4 unique products
    assert len(corpus.docs) == 4
    # 2 unique queries
    assert len(queries.queries) == 2
    # qrels keys match query ids
    assert set(qrels.qrels) == {"0", "1"}
    # inner values are ints
    for qid in qrels.qrels:
        for grade in qrels.qrels[qid].values():
            assert isinstance(grade, int)


def test_build_from_example_rows_corpus_and_queries_content() -> None:
    """Corpus docs carry product titles; queries carry query text."""
    corpus, queries, _ = _build_from_example_rows(_fixture_rows())

    assert corpus.docs["B001"].title == "Alu Stand"
    assert corpus.docs["B004"].title == "USB-C Cable"
    assert queries.queries["0"] == "laptop stand"
    assert queries.queries["1"] == "usb cable"


def test_build_from_example_rows_stable_qids() -> None:
    """qids are assigned by first-seen order, not by query hash."""
    _, queries, _ = _build_from_example_rows(_fixture_rows())
    assert list(queries.queries.keys()) == ["0", "1"]


# ---------------------------------------------------------------------------
# T2 — local parquet round-trip (always runs, pyarrow)
# ---------------------------------------------------------------------------


def _write_tiny_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a tiny ESCI-shaped parquet file using pyarrow."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table(
        {
            "query": [r["query"] for r in rows],
            "product_id": [r["product_id"] for r in rows],
            "product_title": [r["product_title"] for r in rows],
            "esci_label": [r["esci_label"] for r in rows],
        }
    )
    pq.write_table(table, path)


def test_load_esci_from_local_parquet(tmp_path: Path) -> None:
    """load_esci reads a local parquet file and produces correct Corpus/Queries/Qrels."""
    parquet_path = tmp_path / "examples.parquet"
    _write_tiny_parquet(parquet_path, _fixture_rows())

    corpus, queries, qrels = load_esci(parquet_path)

    assert corpus.docs["B001"].title == "Alu Stand"
    assert queries.queries["0"] == "laptop stand"
    assert qrels.qrels["0"]["B001"] == 3
    assert qrels.qrels["1"]["B004"] == 1


def test_load_esci_max_examples_limits_rows(tmp_path: Path) -> None:
    """max_examples slices the first N rows before parsing."""
    parquet_path = tmp_path / "examples.parquet"
    _write_tiny_parquet(parquet_path, _fixture_rows())

    corpus, queries, qrels = load_esci(parquet_path, max_examples=2)

    # only first 2 rows → 1 query, 2 docs
    assert len(queries.queries) == 1
    assert len(corpus.docs) == 2
    assert qrels.qrels["0"]["B001"] == 3


# ---------------------------------------------------------------------------
# T3 — ir_measures eval-readiness (always runs, ir_measures dev dep)
# ---------------------------------------------------------------------------


def test_qrels_scores_with_ir_measures() -> None:
    """The loaded Qrels is consumable by ir_measures — a trivial run yields a valid nDCG.

    This is the eval-readiness proof deferred from the ticket's
    'end-to-end through evaluate()' AC (evaluate is RB-009, not yet built).
    """
    import ir_measures

    _, _, qrels = _build_from_example_rows(_fixture_rows())

    # trivial retrieval: rank the Exact match first (correct), Irrelevant last
    run = {
        "0": {"B001": 3.0, "B002": 2.0, "B003": 0.1},
    }
    measure = ir_measures.nDCG @ 10
    result = ir_measures.calc([measure], qrels.qrels, run)
    ndcg = result.aggregated[measure]

    assert isinstance(ndcg, float)
    assert 0.0 < ndcg <= 1.0


# ---------------------------------------------------------------------------
# T3 — offline download + cache (always runs, no network — AC4)
# ---------------------------------------------------------------------------


def test_download_esci_offline_cache_and_idempotent(tmp_path: Path) -> None:
    """download_esci caches a local file:// source and is idempotent (AC4).

    Always-run (no network): uses a ``file://`` URL so ``urllib`` reads from
    disk. First call downloads to the cache; second call is a cache-hit
    no-op; no ``.tmp`` partial is left behind.
    """
    src = tmp_path / "source.parquet"
    _write_tiny_parquet(src, _fixture_rows())

    cache_dir = tmp_path / "esci-cache"
    url = src.resolve().as_uri()

    # first call: downloads (file:// -> cache)
    cached = download_esci(url=url, cache_dir=cache_dir)
    assert cached.exists()
    assert cached.name == "source.parquet"
    assert cached.parent == cache_dir
    size_first = cached.stat().st_size
    assert size_first > 0

    # second call: cache hit (no re-download)
    cached2 = download_esci(url=url, cache_dir=cache_dir)
    assert cached2 == cached
    assert cached2.stat().st_size == size_first

    # no .tmp partial files left behind
    leftovers = [p for p in cache_dir.iterdir() if p.name.startswith(".")]
    assert leftovers == []


# ---------------------------------------------------------------------------
# T3 — real download + cache (skips offline)
# ---------------------------------------------------------------------------


def test_download_esci_caches_and_is_idempotent(tmp_path: Path) -> None:
    """download_esci fetches the parquet, caches it, and a second call is a no-op.

    Skips gracefully when the network is unreachable.
    """
    import urllib.error

    cache_dir = tmp_path / "esci-cache"
    try:
        path = download_esci(cache_dir=cache_dir)
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        pytest.skip(f"ESCI download failed (offline?): {exc}")

    assert path.exists()
    assert path.suffix == ".parquet"
    assert path.parent == cache_dir

    # second call should hit the cache (no re-download)
    size_before = path.stat().st_size
    path2 = download_esci(cache_dir=cache_dir)
    assert path2 == path
    assert path2.stat().st_size == size_before


def test_load_esci_subset_full_cycle(tmp_path: Path) -> None:
    """load_esci_subset downloads (if needed) and loads a real ESCI subset.

    Skips gracefully when the network is unreachable.
    """
    import urllib.error

    try:
        corpus, queries, qrels = load_esci_subset(
            cache_dir=tmp_path / "cache", max_examples=50
        )
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        pytest.skip(f"ESCI download failed (offline?): {exc}")

    assert len(queries.queries) > 0
    assert len(corpus.docs) > 0
    # every grade must be in the 0-3 range
    for qid in qrels.qrels:
        for grade in qrels.qrels[qid].values():
            assert grade in (0, 1, 2, 3)
