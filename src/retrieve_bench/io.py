"""Readers/writers for the on-disk IR data formats.

Three surfaces, all backed by one atomic-write primitive:

* **BEIR directory layout** — ``load_beir`` / ``save_beir``: ``corpus.jsonl``,
  ``queries.jsonl``, and ``qrels/test.tsv`` (3-col) under a single directory.
* **TREC qrels** — ``load_trec_qrels`` / ``save_trec_qrels``: a standalone
  4-col ``qid\\t0\\tdocid\\trel`` file.
* **JSONL** — ``load_jsonl`` / ``save_jsonl``: generic line-delimited JSON,
  the primitive the BEIR corpus/queries handlers are built on.

Writes are atomic: content is written to a sibling temp file in the target's
directory, then ``os.replace``d into place (atomic on POSIX, same filesystem).
A reader/writer interrupted before the replace never leaves a partial target.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from retrieve_bench.data import Corpus, Doc, Qrels, Queries

# TREC qrels files are tab-separated with a fixed "0" iteration column:
#   qid \t 0 \t docid \t relevance
_TREC_ITERATION = "0"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically.

    Writes to ``<dir>/.<name>.<pid>.tmp`` then ``os.replace``s it onto ``path``.
    The temp file is a sibling of the target so the rename is on one filesystem
    and therefore atomic on POSIX. If this function raises, ``path`` is never
    left as a partial file (it is either unchanged or absent).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    # write+flush+fsync the temp, then atomically rename it into place
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# ----------------------------------------------------------------------------
# TREC qrels (standalone 4-col file)
# ----------------------------------------------------------------------------


def load_trec_qrels(path: Path | str) -> Qrels:
    """Load a 4-col TREC qrels file into a ``Qrels``.

    Each line is ``qid \t iteration \t docid \t relevance``; the iteration
    column is discarded. The resulting ``Qrels.qrels`` has the exact shape
    ``ir_measures`` / ``pytrec_eval`` consume (``dict[str, dict[str, int]]``).
    """
    qrels: dict[str, dict[str, int]] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            qid, _iteration, doc_id, rel = line.split("\t")
            qrels.setdefault(qid, {})[doc_id] = int(rel)
    return Qrels(qrels=qrels)


def save_trec_qrels(path: Path | str, qrels: Qrels) -> None:
    """Atomically write ``qrels`` as a 4-col TREC qrels file.

    Output lines are ``qid \t 0 \t docid \t relevance``. Rows are emitted in
    sorted ``(qid, doc_id)`` order for deterministic output.
    """
    lines: list[str] = []
    for qid in sorted(qrels.qrels):
        for doc_id in sorted(qrels.qrels[qid]):
            lines.append(f"{qid}\t{_TREC_ITERATION}\t{doc_id}\t{qrels.qrels[qid][doc_id]}")
    _atomic_write_text(Path(path), "\n".join(lines) + ("\n" if lines else ""))


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load a JSONL file into a list of dicts (one JSON object per line).

    Blank lines are skipped; a trailing newline is not required.
    """
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(path: Path | str, records: Iterable[dict[str, Any]]) -> None:
    """Atomically write ``records`` as JSONL (one JSON object per line)."""
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    _atomic_write_text(Path(path), text)


# ----------------------------------------------------------------------------
# BEIR directory layout
# ----------------------------------------------------------------------------
#
# A BEIR dataset directory contains:
#   corpus.jsonl   {"_id": doc_id, "title": str, "text": str}
#   queries.jsonl  {"_id": qid,    "text": str}
#   qrels/test.tsv qid \t docid \t score   (3-col; BEIR's convention)
# The ``_id`` fields become the dict keys of Corpus / Queries; the 3-col qrels
# become Qrels with integer grades.

_BEIR_QRELS_REL = "test.tsv"


def _load_beir_qrels(path: Path) -> Qrels:
    """Load a BEIR 3-col qrels TSV (``qid \t docid \t score``).

    Real BEIR qrels files ship with a header row
    (``query-id\tcorpus-id\tscore``). The first non-blank line is skipped if
    its score column does not parse as an integer (the header). Every
    subsequent line must contain a valid integer grade; a malformed grade
    raises ``ValueError`` rather than being silently dropped — for an
    evaluation toolkit, silent qrels loss would inflate scores.
    """
    qrels: dict[str, dict[str, int]] = {}
    first_line = True
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            qid, doc_id, score = line.split("\t")
            if first_line:
                first_line = False
                try:
                    grade = int(score)
                except ValueError:
                    # BEIR header row (query-id\tcorpus-id\tscore): skip.
                    # Headerless files (save_beir output) start with a valid
                    # integer grade and are unaffected.
                    continue
            else:
                grade = int(score)  # strict — malformed rows raise loudly
            qrels.setdefault(qid, {})[doc_id] = grade
    return Qrels(qrels=qrels)


def _save_beir_qrels(path: Path, qrels: Qrels) -> None:
    """Atomically write a BEIR 3-col qrels TSV (``qid \t docid \t score``)."""
    lines: list[str] = []
    for qid in sorted(qrels.qrels):
        for doc_id in sorted(qrels.qrels[qid]):
            lines.append(f"{qid}\t{doc_id}\t{qrels.qrels[qid][doc_id]}")
    _atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def load_beir(directory: Path | str) -> tuple[Corpus, Queries, Qrels]:
    """Load a BEIR directory into ``(Corpus, Queries, Qrels)``.

    Reads ``corpus.jsonl``, ``queries.jsonl``, and ``qrels/test.tsv`` relative
    to ``directory``.
    """
    base = Path(directory)
    corpus_records = load_jsonl(base / "corpus.jsonl")
    query_records = load_jsonl(base / "queries.jsonl")
    corpus = Corpus(
        docs={
            str(r["_id"]): Doc(title=str(r.get("title", "")), text=str(r["text"]))
            for r in corpus_records
        }
    )
    queries = Queries(queries={str(r["_id"]): str(r["text"]) for r in query_records})
    qrels = _load_beir_qrels(base / "qrels" / _BEIR_QRELS_REL)
    return corpus, queries, qrels


def save_beir(
    directory: Path | str, corpus: Corpus, queries: Queries, qrels: Qrels
) -> None:
    """Atomically write ``(corpus, queries, qrels)`` as a BEIR directory.

    Creates ``directory`` (and ``directory/qrels``) if absent. Each file is
    written atomically; the directory as a whole is not transactional.
    """
    base = Path(directory)
    corpus_jsonl = [
        {"_id": doc_id, "title": doc.title, "text": doc.text}
        for doc_id, doc in corpus.docs.items()
    ]
    queries_jsonl = [{"_id": qid, "text": text} for qid, text in queries.queries.items()]
    save_jsonl(base / "corpus.jsonl", corpus_jsonl)
    save_jsonl(base / "queries.jsonl", queries_jsonl)
    _save_beir_qrels(base / "qrels" / _BEIR_QRELS_REL, qrels)
