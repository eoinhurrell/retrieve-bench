"""Retrieval primitives: the ``Hit`` value type and the ``Retriever`` protocol.

Every concrete retriever (BM25, dense, ColBERT) implements :class:`Retriever`,
so downstream code — the evaluation ``Pipeline`` (RB-008), ``evaluate()``
(RB-009) — depends only on the protocol, never on a specific implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class Hit:
    """A single retrieved document: its id and the retriever's relevance score.

    Scores are comparable *within* one retriever's result list (higher is
    better); they are not normalised across retriever types.
    """

    doc_id: str
    score: float


@runtime_checkable
class Retriever(Protocol):
    """A retrieval backend: return the top-``k`` docs for a query."""

    def search(self, query: str, k: int) -> list[Hit]:
        """Return up to ``k`` hits ranked by descending relevance score."""
        ...
