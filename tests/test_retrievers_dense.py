"""Tests for the ``DenseRetriever`` (sentence-transformers, MiniLM-L6-v2).

The toy corpus is designed around pure synonymy: the query shares zero content
tokens with the semantically correct document, so BM25 (lexical) degenerates
to all-zero scores while the dense retriever resolves the synonym mapping.
"""

from __future__ import annotations

from pathlib import Path

from retrieve_bench.retrievers import BM25Retriever, Hit, Retriever
from retrieve_bench.retrievers.dense import DenseRetriever

# Query: "domestic feline pet" — every content word is a synonym of a word in
# d1, with zero lexical overlap. Distractors are maximally distant topically.
TOY_CORPUS: dict[str, str] = {
    "d1": "house cat companion animal care guide",
    "d2": "python programming language tutorial examples",
    "d3": "mountain biking trail review equipment",
    "d4": "financial market analysis quarterly report",
}
SEMANTIC_QUERY = "domestic feline pet"


def test_dense_returns_correct_semantic_top1() -> None:
    """The query shares no tokens with d1 but is its semantic synonym.

    MiniLM-L6-v2 resolves the synonym mapping (domestic→house, feline→cat,
    pet→companion animal) and ranks d1 first.
    """
    retriever = DenseRetriever(TOY_CORPUS)
    hits = retriever.search(SEMANTIC_QUERY, k=4)

    assert len(hits) == 4
    assert hits[0].doc_id == "d1"


def test_dense_beats_bm25_on_synonymy() -> None:
    """BM25 degenerates to all-zero scores on zero-overlap queries.

    This is the core motivation for dense retrieval: lexical methods cannot
    bridge synonymy. The contrast test proves the toy set genuinely defeats
    BM25 (not just that dense happens to agree with it).
    """
    bm25_hits = BM25Retriever(TOY_CORPUS).search(SEMANTIC_QUERY, k=4)
    # BM25 scores are all 0.0 — no token overlap with any document.
    assert all(h.score == 0.0 for h in bm25_hits)

    # Dense retriever unambiguously ranks the synonym doc first.
    dense_hits = DenseRetriever(TOY_CORPUS).search(SEMANTIC_QUERY, k=4)
    assert dense_hits[0].doc_id == "d1"


def test_dense_caches_model_in_cache_folder(tmp_path: Path) -> None:
    """Model files appear in ``cache_folder`` after construction.

    This is the observable proof of the download + cache lifecycle: the first
    instantiation downloads to the specified path; subsequent loads reuse it.
    """
    retriever = DenseRetriever(TOY_CORPUS, cache_folder=str(tmp_path))

    # The model directory should exist and contain model files (not empty).
    model_dirs = list(tmp_path.iterdir())
    assert len(model_dirs) >= 1

    # The retriever works (sanity: construction didn't silently fail).
    hits = retriever.search("house cat", k=1)
    assert len(hits) == 1


def test_dense_results_are_score_descending() -> None:
    """Cosine similarities are returned in descending order (best first)."""
    hits = DenseRetriever(TOY_CORPUS).search("companion animal", k=4)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_dense_returns_native_hit_types() -> None:
    """Hits are plain ``Hit`` dataclasses with native ``float`` scores.

    Guards against numpy scalar types leaking through the boundary.
    """
    hit = DenseRetriever(TOY_CORPUS).search("cat care", k=1)[0]
    assert isinstance(hit, Hit)
    assert type(hit.score) is float
    assert type(hit.doc_id) is str


def test_dense_retriever_satisfies_protocol() -> None:
    """``DenseRetriever`` is structurally a ``Retriever`` (runtime check)."""
    retriever: Retriever = DenseRetriever(TOY_CORPUS)  # mypy-checked assignment
    assert isinstance(retriever, Retriever)
