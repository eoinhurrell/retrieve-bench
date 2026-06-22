"""Core data containers for retrieve-bench.

Thin dataclasses wrapping dicts: the three IR objects every retrieval eval
manipulates — a corpus, a set of queries, and a set of relevance judgements
(qrels). They compare by value (dataclass ``__eq__``), so a load -> save ->
load round-trip can assert equality against the originals.

These are deliberately minimal: no mutation API, no indexing, no validation
against real datasets. Downstream tickets (retrievers, evaluate, ESCI loader)
build on these.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Doc:
    """A single corpus document.

    Maps directly to a BEIR ``corpus.jsonl`` record (minus its ``_id``, which
    becomes the ``Corpus`` key). ``title`` is ``""`` for corpora without titles.
    """

    title: str
    text: str


@dataclass
class Corpus:
    """A corpus: ``doc_id -> Doc``."""

    docs: dict[str, Doc]


@dataclass
class Queries:
    """A set of queries: ``qid -> query text``."""

    queries: dict[str, str]


@dataclass
class Qrels:
    """Relevance judgements: ``qid -> {doc_id -> relevance grade}``.

    Grades are integers (e.g. ESCI E/S/C/I = 3/2/1/0; binary relevance = 0/1).
    The ``qrels`` dict has the exact shape ``ir_measures`` / ``pytrec_eval``
    consume (``dict[str, dict[str, int]]``).
    """

    qrels: dict[str, dict[str, int]]
