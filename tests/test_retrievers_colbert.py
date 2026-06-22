"""Tests for the ColBERT retriever (RB-007).

The headline test (``test_semantic_top_1_zero_lexical_overlap``) is the one
that justifies ColBERT's existence in retrieve-bench: it must rank a
semantically-related but lexically-disjoint document above all others —
something BM25 structurally cannot do. It requires a network connection on
first run to download ``answerdotai/answerai-colbert-small-v1`` (~500MB);
subsequent runs use the HF cache.
"""

from __future__ import annotations

import pytest

from retrieve_bench.retrievers.base import Retriever
from retrieve_bench.retrievers.colbert import ColBERTSmallRetriever

# A toy corpus where the "right" answer shares zero lexical tokens with the
# query — BM25 would return an arbitrary near-zero-score doc here, but
# ColBERT's late-interaction MaxSim captures the semantic match.
TOY_CORPUS: dict[str, str] = {
    "d1": "The cat sat on the mat by the warm fireplace.",
    "d2": "Dogs are loyal companions that enjoy long walks outdoors.",
    "d3": "Quantum computing leverages superposition and entanglement.",
    "d4": "A feline kitten purred softly on the rug near the fire.",
    "d5": "Portfolio optimisation uses mean-variance analysis.",
}


@pytest.fixture(scope="module")
def retriever() -> ColBERTSmallRetriever:
    """Load the model once per module (downloads on first run, ~500MB)."""
    return ColBERTSmallRetriever(TOY_CORPUS)


def test_semantic_top_1_zero_lexical_overlap(retriever: ColBERTSmallRetriever) -> None:
    """ColBERT ranks a semantically-matching doc top-1 even with zero shared tokens.

    Query "kitty napping beside the hearth" shares no non-stopword with any
    doc; the correct answer is d1 (cat/fireplace) or d4 (feline/fire). BM25
    would fail this — ColBERT must not.
    """
    hits = retriever.search("kitty napping beside the hearth", k=3)
    assert len(hits) == 3
    assert hits[0].doc_id in {"d1", "d4"}
    # Scores must be descending.
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_financial_query_ranks_d5_top(retriever: ColBERTSmallRetriever) -> None:
    """A finance query ranks the portfolio doc top-1."""
    hits = retriever.search("financial risk modelling", k=1)
    assert hits[0].doc_id == "d5"


def test_k_clamped_to_corpus_size(retriever: ColBERTSmallRetriever) -> None:
    """Requesting more docs than the corpus has returns all, not an error."""
    hits = retriever.search("anything", k=100)
    assert len(hits) == len(TOY_CORPUS)


def test_implements_retriever_protocol(retriever: ColBERTSmallRetriever) -> None:
    """ColBERTSmallRetriever satisfies the runtime-checkable Retriever protocol."""
    assert isinstance(retriever, Retriever)


def test_empty_corpus_yields_empty_list() -> None:
    """An empty corpus does not crash and returns no hits."""
    empty = ColBERTSmallRetriever({})
    assert empty.search("query", k=3) == []
