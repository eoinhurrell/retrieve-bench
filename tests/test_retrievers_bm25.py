"""Tests for the ``Retriever`` protocol and ``BM25Retriever``.

The toy corpus is deliberately keyword-rich because ``bm25s.tokenize`` strips
English stopwords by default — stopword-heavy prose collapses every score to
0.0 and the ranking becomes degenerate.
"""

from __future__ import annotations

from retrieve_bench.retrievers import BM25Retriever, Hit, Retriever

# doc_id -> text. Query terms below each appear in exactly one document, so the
# correct top-1 is unambiguous.
TOY_CORPUS: dict[str, str] = {
    "d1": "transformer attention mechanism explained",
    "d2": "convolutional neural networks for image classification",
    "d3": "medieval european castles and fortifications",
    "d4": "renaissance art and classical sculpture",
}


def test_bm25_returns_correct_top1_on_toy_corpus() -> None:
    """The discriminative query term appears in exactly one doc (d2)."""
    retriever = BM25Retriever(TOY_CORPUS)
    hits = retriever.search("image classification", k=4)

    assert len(hits) == 4
    top = hits[0]
    assert top.doc_id == "d2"
    # BM25 score for a term present in one doc of a 4-doc corpus is strictly
    # positive; the degenerate all-zeros case would mean tokenization failed.
    assert top.score > 0.0
    # Returned ids are the caller-supplied keys, not bm25s internal indices.
    assert all(h.doc_id in TOY_CORPUS for h in hits)


def test_bm25_results_are_score_descending() -> None:
    """bm25s returns results pre-sorted; the contract preserves that order."""
    hits = BM25Retriever(TOY_CORPUS).search("transformer attention", k=4)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_bm25_clamps_k_above_corpus_size() -> None:
    """k > len(corpus) returns at most len(corpus) hits, no crash.

    bm25s itself raises ValueError when k exceeds the corpus size, so the
    retriever clamps internally.
    """
    hits = BM25Retriever(TOY_CORPUS).search("classification", k=99)
    assert len(hits) == len(TOY_CORPUS)


def test_bm25_returns_native_hit_types() -> None:
    """Hits are plain ``Hit`` dataclasses with native ``float`` scores.

    Guards against numpy scalar types leaking through the bm25s boundary.
    """
    hit = BM25Retriever(TOY_CORPUS).search("castles", k=1)[0]
    assert isinstance(hit, Hit)
    assert type(hit.score) is float
    assert type(hit.doc_id) is str


def test_bm25_retriever_satisfies_protocol() -> None:
    """``BM25Retriever`` is structurally a ``Retriever`` (runtime check)."""
    retriever: Retriever = BM25Retriever(TOY_CORPUS)  # mypy-checked assignment
    assert isinstance(retriever, Retriever)
