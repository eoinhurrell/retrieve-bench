"""Hybrid retrieval: compose multiple retrievers via Reciprocal Rank Fusion.

The core opinionated default of retrieve-bench is "hybrid is the default, not
the option". This module delivers that: :class:`Pipeline` chains one or more
:class:`~retrieve_bench.retrievers.base.Retriever` instances, fuses their
ranked lists via :func:`rrf_fuse` (Reciprocal Rank Fusion), optionally applies
a :class:`Reranker`, and returns a single fused ranked list.

Because :class:`Pipeline` itself implements the ``Retriever`` protocol — its
:meth:`Pipeline.search` has the same signature as any other retriever's — it
flows through :func:`retrieve_bench.evaluate.evaluate` unchanged. No special
casing is needed: evaluate a pipeline exactly as you would evaluate BM25.

Example::

    from retrieve_bench import evaluate
    from retrieve_bench.pipeline import Pipeline
    from retrieve_bench.retrievers import BM25Retriever, DenseRetriever

    pipeline = Pipeline([BM25Retriever(corpus), DenseRetriever(corpus)])
    scores = evaluate(pipeline, queries, qrels, ["RR", "Recall@10"])
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from retrieve_bench.retrievers.base import Hit, Retriever

#: Default RRF constant. The standard value from Cormack, Clarke & Büttcher's
#: original paper. Controls how steeply rank position discounts contribution:
#: higher values flatten the contribution curve (making rank-1 less dominant).
_DEFAULT_RRF_K = 60


def rrf_fuse(
    ranked_lists: list[list[Hit]],
    *,
    rrf_k: int = _DEFAULT_RRF_K,
    k: int,
) -> list[Hit]:
    """Fuse multiple ranked lists via Reciprocal Rank Fusion (RRF).

    For each document that appears in any input list, its fused score is::

        score(d) = Σ  1 / (rrf_k + rank_i(d))

    where ``rank_i(d)`` is the 1-indexed rank of document ``d`` in list ``i``
    (rank 1 = top result). Documents appearing in multiple lists accumulate
    contributions from each. The result is sorted by fused score descending,
    with ties broken by ``doc_id`` ascending for determinism, and truncated to
    the top-``k``.

    Parameters
    ----------
    ranked_lists:
        One ranked list per retriever (each already sorted by that retriever's
        own relevance score descending).
    rrf_k:
        RRF damping constant (default 60, the standard value).
    k:
        Number of fused hits to return.

    Returns
    -------
    list[Hit]
        Up to ``k`` hits, each with its fused RRF score as ``Hit.score``,
        sorted by fused score descending then ``doc_id`` ascending.
    """
    fused: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, hit in enumerate(ranked, start=1):
            fused[hit.doc_id] = fused.get(hit.doc_id, 0.0) + 1.0 / (rrf_k + rank)

    merged = [
        Hit(doc_id=doc_id, score=score)
        for doc_id, score in fused.items()
    ]
    merged.sort(key=lambda h: (-h.score, h.doc_id))
    return merged[:k]


@runtime_checkable
class Reranker(Protocol):
    """A reranker: re-order an initial ranked list using a query.

    A reranker sees the *full* fused ranked list and may reorder it using any
    signal (cross-encoder relevance, LLM-as-judge, business rules). Concrete
    implementations are not provided in v0.1 — the protocol is the contract
    that lets downstream code depend on the interface, not a specific model.
    """

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        """Re-order *hits* (best first) for the given *query*."""
        ...


class Pipeline:
    """A hybrid retrieval pipeline: fuse multiple retrievers via RRF.

    Chains one or more :class:`~retrieve_bench.retrievers.base.Retriever`
    instances and an optional :class:`Reranker`. Each retriever is queried
    independently; their results are fused via :func:`rrf_fuse`; the optional
    reranker is applied post-fusion; the top-``k`` hits are returned.

    Because :class:`Pipeline` implements the ``Retriever`` protocol (it has a
    ``search(self, query: str, k: int) -> list[Hit]`` method), it can be passed
    to :func:`~retrieve_bench.evaluate.evaluate` exactly like a single
    retriever — no API change required downstream.
    """

    def __init__(
        self,
        retrievers: list[Retriever],
        reranker: Reranker | None = None,
        *,
        rrf_k: int = _DEFAULT_RRF_K,
    ) -> None:
        self._retrievers = list(retrievers)
        self._reranker = reranker
        self._rrf_k = rrf_k

    def search(self, query: str, k: int) -> list[Hit]:
        """Return the top-``k`` RRF-fused hits across all retrievers.

        Each retriever is queried for its own top-``k``; the results are fused
        via :func:`rrf_fuse`; if a reranker is set, it reorders the fused list;
        the final top-``k`` is returned.
        """
        ranked_lists = [r.search(query, k) for r in self._retrievers]
        fused = rrf_fuse(ranked_lists, rrf_k=self._rrf_k, k=k)
        if self._reranker is not None:
            reranked = self._reranker.rerank(query, fused)
            return reranked[:k]
        return fused
