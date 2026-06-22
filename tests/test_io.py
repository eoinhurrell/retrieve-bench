"""Tests for retrieve-bench IO (RB-004).

Covers T2 (JSONL), T3 (TREC qrels), T4 (BEIR round-trip) and T5 (atomic
interrupt). Each test pins an acceptance criterion in ``## Context``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from retrieve_bench.data import Corpus, Doc, Qrels, Queries
from retrieve_bench.io import load_jsonl, load_trec_qrels, save_jsonl, save_trec_qrels

# --------------------------------------------------------------------------- T2


def test_jsonl_round_trip(tmp_path: Path) -> None:
    """save_jsonl -> load_jsonl preserves a list of JSON objects (AC4)."""
    records = [
        {"_id": "d1", "title": "Alpha", "text": "first doc"},
        {"_id": "d2", "title": "", "text": "second"},
        {"_id": "q1", "text": "a query"},
    ]
    out = tmp_path / "x.jsonl"
    save_jsonl(out, records)
    assert load_jsonl(out) == records


def test_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    """load_jsonl tolerates blank/whitespace-only lines."""
    out = tmp_path / "blank.jsonl"
    out.write_text('{"a": 1}\n\n  \n{"b": 2}\n', encoding="utf-8")
    assert load_jsonl(out) == [{"a": 1}, {"b": 2}]


# --------------------------------------------------------------------------- T3


def test_trec_qrels_round_trip(tmp_path: Path) -> None:
    """save_trec_qrels -> load_trec_qrels preserves Qrels (AC3)."""
    original = Qrels(qrels={"q1": {"d1": 3, "d2": 0}, "q2": {"d3": 1}})
    out = tmp_path / "qrels.tsv"
    save_trec_qrels(out, original)
    loaded = load_trec_qrels(out)
    assert loaded == original


def test_trec_qrels_is_4_col_with_iteration_zero(tmp_path: Path) -> None:
    """The on-disk TREC file is literally ``qid\t0\tdocid\trel`` (AC3)."""
    out = tmp_path / "qrels.tsv"
    save_trec_qrels(out, Qrels(qrels={"q1": {"d1": 2}}))
    line = out.read_text(encoding="utf-8").strip()
    assert line == "q1\t0\td1\t2"


def test_trec_qrels_shape_consumable_by_ir_measures(tmp_path: Path) -> None:
    """Loaded qrels dict is ``dict[str, dict[str, int]]`` (AC3)."""
    out = tmp_path / "qrels.tsv"
    out.write_text("q1\t0\td1\t1\nq1\t0\td2\t0\nq2\t0\td1\t3\n", encoding="utf-8")
    qrels = load_trec_qrels(out).qrels
    # exact nested-dict shape ir_measures / pytrec_eval expect
    assert isinstance(qrels, dict)
    assert all(isinstance(inner, dict) for inner in qrels.values())
    assert all(isinstance(grade, int) for inner in qrels.values() for grade in inner.values())
    assert qrels == {"q1": {"d1": 1, "d2": 0}, "q2": {"d1": 3}}


# --------------------------------------------------------------------------- T4


def _sample() -> tuple[Corpus, Queries, Qrels]:
    """An in-memory BEIR-shaped sample for round-trip tests."""
    corpus = Corpus(
        docs={
            "d1": Doc(title="Alpha", text="the first document about cats"),
            "d2": Doc(title="", text="a title-less doc about dogs"),
        }
    )
    queries = Queries(queries={"q1": "cats", "q2": "dogs"})
    qrels = Qrels(qrels={"q1": {"d1": 3, "d2": 0}, "q2": {"d2": 2}})
    return corpus, queries, qrels


def test_beir_round_trip_preserves_equality(tmp_path: Path) -> None:
    """save_beir -> load_beir returns objects == to the originals (AC2)."""
    from retrieve_bench.io import load_beir, save_beir

    corpus, queries, qrels = _sample()
    d = tmp_path / "dataset"
    save_beir(d, corpus, queries, qrels)

    # the on-disk layout matches BEIR's documented filenames
    assert (d / "corpus.jsonl").is_file()
    assert (d / "queries.jsonl").is_file()
    assert (d / "qrels" / "test.tsv").is_file()

    loaded_corpus, loaded_queries, loaded_qrels = load_beir(d)
    assert loaded_corpus == corpus
    assert loaded_queries == queries
    assert loaded_qrels == qrels


def test_beir_qrels_file_is_3_col(tmp_path: Path) -> None:
    """The BEIR qrels file is the 3-col ``qid\tdocid\tscore`` convention."""
    from retrieve_bench.io import save_beir

    _, _, qrels = _sample()
    d = tmp_path / "dataset"
    save_beir(d, Corpus(docs={}), Queries(queries={}), qrels)
    first_line = (d / "qrels" / "test.tsv").read_text(encoding="utf-8").splitlines()[0]
    assert first_line.count("\t") == 2
    assert first_line.split("\t")[1] == "d1"  # doc id is the middle column


def test_beir_qrels_skips_header_row(tmp_path: Path) -> None:
    """load_beir skips a BEIR qrels header row (``query-id\tcorpus-id\tscore``).

    Real BEIR qrels ship with this header; the parser must not crash on
    ``int("score")``. Headerless files (written by save_beir) must still
    parse identically. This is the gap that masked the header bug in RB-004's
    symmetric round-trip fixtures.
    """
    from retrieve_bench.io import load_beir, save_beir

    corpus, queries, qrels = _sample()
    d = tmp_path / "dataset"
    save_beir(d, corpus, queries, qrels)

    # Prepend the real BEIR header to the qrels file
    qrels_path = d / "qrels" / "test.tsv"
    original = qrels_path.read_text(encoding="utf-8")
    qrels_path.write_text("query-id\tcorpus-id\tscore\n" + original, encoding="utf-8")

    _, _, loaded_qrels = load_beir(d)
    assert loaded_qrels == qrels


def test_beir_qrels_corrupt_data_row_raises(tmp_path: Path) -> None:
    """A non-integer grade on a data row (not the header) raises ValueError.

    The header-skip is scoped to the first non-blank line only; every
    subsequent line must contain a valid integer grade. Silently dropping a
    corrupt grade would inflate retrieval scores — the worst-case failure
    mode for an evaluation toolkit.
    """
    from retrieve_bench.io import load_beir

    d = tmp_path / "dataset"
    d.mkdir()
    (d / "corpus.jsonl").write_text(
        '{"_id": "d1", "title": "", "text": "x"}\n', encoding="utf-8"
    )
    (d / "queries.jsonl").write_text(
        '{"_id": "q1", "text": "q"}\n', encoding="utf-8"
    )
    qrels_path = d / "qrels" / "test.tsv"
    qrels_path.parent.mkdir(parents=True)
    # Header row (skipped) + valid row + corrupt data row
    qrels_path.write_text(
        "query-id\tcorpus-id\tscore\n"
        "q1\td1\t1\n"
        "q1\td2\tBOGUS\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid literal"):
        load_beir(d)


# --------------------------------------------------------------------------- T5


def test_atomic_write_leaves_no_partial_file_on_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the atomic rename is interrupted, the target is never partial (AC5).

    Monkeypatch ``os.replace`` to raise: the temp file is written but the
    rename never happens, so the target must not exist at all (not a partial
    file, not an empty file). This is what makes the write atomic.
    """
    target = tmp_path / "out.tsv"

    def boom(src: str, dst: str) -> None:
        raise OSError("simulated interruption during rename")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="simulated interruption"):
        save_trec_qrels(target, Qrels(qrels={"q1": {"d1": 1}}))

    # target was never atomically swapped in -> it must not exist
    assert not target.exists()


def test_atomic_write_overwrites_existing_cleanly(tmp_path: Path) -> None:
    """A successful atomic write fully replaces prior content (AC5)."""
    target = tmp_path / "out.tsv"
    target.write_text("STALE\n", encoding="utf-8")
    save_trec_qrels(target, Qrels(qrels={"q9": {"d9": 1}}))
    assert target.read_text(encoding="utf-8").strip() == "q9\t0\td9\t1"

