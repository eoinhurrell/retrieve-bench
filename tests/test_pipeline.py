"""Tests for the hybrid Pipeline and RRF fusion."""

from __future__ import annotations

import math

from retrieve_bench.data import Qrels, Queries
from retrieve_bench.evaluate import evaluate
from retrieve_bench.pipeline import Pipeline, Reranker, rrf_fuse
from retrieve_bench.retrievers.base import Hit, Retriever
from retrieve_bench.retrievers.bm25 import BM25Retriever


class StubRetriever:
    """A retriever that returns a fixed ranked list, ignoring the query.

    Enables deterministic RRF fusion tests with known ranks — no model,
    no tokenization, no randomness.
    """

    def __init__(self, hits: list[Hit]) -> None:
        self._hits = hits

    def search(self, query: str, k: int) -> list[Hit]:
        return self._hits[:k]


class StubReranker:
    """A reranker that reverses the input list (bottom-first → top-first)."""

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        return list(reversed(hits))


# ---------------------------------------------------------------------------
# T1: rrf_fuse — hand-computed reference
# ---------------------------------------------------------------------------


def test_rrf_fuse_hand_computed_reference() -> None:
    """RRF fused scores match a hand-computed reference to 6 decimal places.

    Setup (rrf_k = 60, 1-indexed ranks):
        Retriever A: doc1@1, doc2@2
        Retriever B: doc2@1, doc3@2

    Expected contributions:
        doc1: 1/(60+1) = 1/61                    ≈ 0.016393
        doc2: 1/(60+2) + 1/(60+1) = 1/62 + 1/61  ≈ 0.032522
        doc3: 1/(60+2) = 1/62                    ≈ 0.016129

    Fused order: doc2 (highest), then doc1, then doc3.
    """
    rrf_k = 60
    list_a = [Hit("doc1", 10.0), Hit("doc2", 8.0)]
    list_b = [Hit("doc2", 9.0), Hit("doc3", 7.0)]

    result = rrf_fuse([list_a, list_b], rrf_k=rrf_k, k=10)

    # Hand-computed expected scores
    expected = {
        "doc1": 1 / 61,
        "doc2": 1 / 62 + 1 / 61,
        "doc3": 1 / 62,
    }

    assert len(result) == 3
    # Order: doc2 (highest), then doc1, then doc3
    assert [h.doc_id for h in result] == ["doc2", "doc1", "doc3"]
    # Scores match to 6 decimal places
    for hit in result:
        assert math.isclose(hit.score, expected[hit.doc_id], abs_tol=1e-6), (
            f"{hit.doc_id}: {hit.score} != {expected[hit.doc_id]}"
        )


def test_rrf_fuse_tie_break_by_doc_id() -> None:
    """Docs with equal fused scores break ties by doc_id ascending."""
    # doc_a and doc_b both at rank 1 in different lists → equal fused score
    list_a = [Hit("doc_b", 10.0)]
    list_b = [Hit("doc_a", 10.0)]
    result = rrf_fuse([list_a, list_b], rrf_k=60, k=10)
    # Same score (1/61 each), tie-break: doc_a before doc_b
    assert [h.doc_id for h in result] == ["doc_a", "doc_b"]
    assert math.isclose(result[0].score, result[1].score, abs_tol=1e-12)


def test_rrf_fuse_custom_rrf_k() -> None:
    """A smaller rrf_k makes rank-1 more dominant (steeper discount)."""
    list_a = [Hit("doc1", 10.0)]
    list_b = [Hit("doc1", 10.0)]
    # doc1 at rank 1 in both lists; fused = 2/(rrf_k+1)
    result_k1 = rrf_fuse([list_a, list_b], rrf_k=1, k=1)
    result_k60 = rrf_fuse([list_a, list_b], rrf_k=60, k=1)
    assert math.isclose(result_k1[0].score, 2.0 / 2, abs_tol=1e-12)
    assert math.isclose(result_k60[0].score, 2.0 / 61, abs_tol=1e-12)


def test_rrf_fuse_respects_k_limit() -> None:
    """Only top-k fused results are returned."""
    lists = [[Hit(f"d{i}", float(10 - i)) for i in range(10)]]
    result = rrf_fuse(lists, rrf_k=60, k=3)
    assert len(result) == 3
    assert [h.doc_id for h in result] == ["d0", "d1", "d2"]


def test_rrf_fuse_empty_input() -> None:
    """Empty ranked lists yield an empty result."""
    assert rrf_fuse([], rrf_k=60, k=10) == []
    assert rrf_fuse([[]], rrf_k=60, k=10) == []


# ---------------------------------------------------------------------------
# T2: Pipeline — protocol conformance + reranker wiring
# ---------------------------------------------------------------------------


def test_pipeline_satisfies_retriever_protocol() -> None:
    """Pipeline implements the Retriever protocol structurally."""
    pipeline = Pipeline([StubRetriever([Hit("d1", 1.0)])])
    assert isinstance(pipeline, Retriever)


def test_pipeline_search_fuses_multiple_retrievers() -> None:
    """Pipeline.search fuses two retrievers' results via RRF."""
    list_a = [Hit("doc1", 10.0), Hit("doc2", 8.0)]
    list_b = [Hit("doc2", 9.0), Hit("doc3", 7.0)]
    pipeline = Pipeline([StubRetriever(list_a), StubRetriever(list_b)])

    result = pipeline.search("query", k=10)

    # Same expected fused order as the hand-computed reference test
    assert [h.doc_id for h in result] == ["doc2", "doc1", "doc3"]


def test_pipeline_with_reranker() -> None:
    """A reranker reorders the fused list post-fusion."""
    list_a = [Hit("doc1", 10.0), Hit("doc2", 8.0)]
    list_b = [Hit("doc2", 9.0), Hit("doc3", 7.0)]
    # StubReranker reverses the list
    pipeline = Pipeline(
        [StubRetriever(list_a), StubRetriever(list_b)],
        reranker=StubReranker(),
    )
    result = pipeline.search("query", k=3)
    # Fused order was [doc2, doc1, doc3]; reversed → [doc3, doc1, doc2]
    assert [h.doc_id for h in result] == ["doc3", "doc1", "doc2"]


def test_pipeline_respects_k_limit() -> None:
    """Pipeline.search returns at most k results."""
    list_a = [Hit(f"d{i}", float(10 - i)) for i in range(5)]
    pipeline = Pipeline([StubRetriever(list_a)])
    result = pipeline.search("query", k=2)
    assert len(result) == 2


def test_reranker_is_runtime_checkable() -> None:
    """The Reranker protocol is runtime_checkable."""
    assert isinstance(StubReranker(), Reranker)


# ---------------------------------------------------------------------------
# T3: evaluate integration — Pipeline flows through evaluate() unchanged
# ---------------------------------------------------------------------------


def test_evaluate_with_pipeline_returns_valid_score() -> None:
    """evaluate() scores a Pipeline without any API change.

    This is the load-bearing integration property: Pipeline implements
    Retriever, so evaluate treats it exactly like BM25Retriever.
    """
    # Flatten Corpus{title, text} → Mapping[str, str] (the RB-017 adapter,
    # done inline here since this test needs a real retriever through evaluate)
    corpus_texts: dict[str, str] = {
        "d1": "machine learning models for classification",
        "d2": "deep neural networks for image recognition",
        "d3": "statistical methods in data analysis",
    }
    queries = Queries(queries={"q1": "neural network classification"})
    qrels = Qrels(qrels={"q1": {"d1": 1, "d2": 1}})

    pipeline = Pipeline([BM25Retriever(corpus_texts)])
    scores = evaluate(pipeline, queries, qrels, ["RR"])

    assert "RR" in scores
    assert 0.0 <= scores["RR"] <= 1.0


def test_evaluate_with_hybrid_pipeline() -> None:
    """A multi-retriever Pipeline also scores through evaluate()."""
    queries = Queries(queries={"q1": "neural network classification"})
    qrels = Qrels(qrels={"q1": {"d1": 1, "d2": 1}})

    # Two stub retrievers with known overlap → RRF fusion
    list_a = [Hit("d1", 10.0), Hit("d2", 5.0), Hit("d3", 1.0)]
    list_b = [Hit("d2", 10.0), Hit("d1", 5.0), Hit("d3", 1.0)]
    pipeline = Pipeline([StubRetriever(list_a), StubRetriever(list_b)])

    scores = evaluate(pipeline, queries, qrels, ["RR", "Recall@10"])

    assert "RR" in scores
    assert "Recall@10" in scores
    assert 0.0 <= scores["RR"] <= 1.0
    assert 0.0 <= scores["Recall@10"] <= 1.0
