"""Score retrieval results against relevance judgements via ``ir_measures``.

:func:`evaluate` is the single entry point: it runs a retriever over a set of
queries, builds an ir_measures *run* (``qid -> {doc_id -> score}``), and scores
it against qrels for caller-specified metrics. No metric math is hand-rolled —
``ir_measures`` handles tied scores, graded relevance, and edge cases.

The function takes a :class:`~retrieve_bench.retrievers.base.Retriever` (the
protocol from RB-005), not a Pipeline (RB-008, unbuilt). When RB-008 lands, a
``Pipeline`` that implements the ``Retriever`` protocol flows through unchanged.

Example::

    from retrieve_bench import evaluate
    from retrieve_bench.retrievers import BM25Retriever

    retriever = BM25Retriever(corpus)
    scores = evaluate(
        retriever, queries, qrels,
        ["RR", "Recall@10", "Recall@25", "Recall@50", "Recall@75", "Recall@100"],
    )
    # scores == {"RR": 0.65, "Recall@10": 0.42, ...}
"""

from __future__ import annotations

from collections.abc import Sequence

import ir_measures

from retrieve_bench.data import Qrels, Queries
from retrieve_bench.retrievers.base import Retriever

#: Default retrieval depth when no metric in the requested set carries a cutoff
#: (e.g. bare ``RR``, ``AP``). Picked to be deep enough that cutoffless metrics
#: see a meaningful result list without being needlessly expensive.
_DEFAULT_K = 100


def _max_cutoff(metrics: list[ir_measures.Measure]) -> int:
    """Return the retrieval depth needed to satisfy all requested metrics.

    Each metric's cutoff (the ``@N`` in ``Recall@10``) is read from its parsed
    ``params``. Metrics without a cutoff (``RR``, ``AP``) contribute
    :data:`_DEFAULT_K`. The max across all metrics ensures one retriever pass
    suffices — no metric sees fewer docs than its cutoff requires.
    """
    effective = [m.params.get("cutoff") or _DEFAULT_K for m in metrics]
    return max(effective) if effective else _DEFAULT_K


def _build_run(
    retriever: Retriever,
    queries: Queries,
    k: int,
) -> dict[str, dict[str, float]]:
    """Run *retriever* over every query and collect an ir_measures run.

    The run is ``qid -> {doc_id -> score}`` — ir_measures' native run format.
    Hits from ``retriever.search`` are re-sorted by ``(-score, doc_id)`` so that
    exact-score ties break deterministically by document id, making the
    resulting run reproducible across re-runs regardless of the retriever's own
    internal tie ordering.
    """
    run: dict[str, dict[str, float]] = {}
    for qid, query_text in queries.queries.items():
        hits = retriever.search(query_text, k)
        ranked = sorted(hits, key=lambda h: (-h.score, h.doc_id))
        run[qid] = {h.doc_id: h.score for h in ranked[:k]}
    return run


def evaluate(
    retriever: Retriever,
    queries: Queries,
    qrels: Qrels,
    metrics: Sequence[str],
    *,
    k: int | None = None,
) -> dict[str, float]:
    """Score *retriever*'s output against *qrels* for the requested *metrics*.

    Parameters
    ----------
    retriever:
        Any object implementing the :class:`~retrieve_bench.retrievers.base.Retriever`
        protocol (``search(query, k) -> list[Hit]``).
    queries:
        The query set to evaluate over.
    qrels:
        Relevance judgements (``qid -> {doc_id -> grade}``).
    metrics:
        ir_measures spec strings, e.g. ``["RR", "Recall@10", "nDCG@10"]``.
        Each is parsed via ``ir_measures.parse_measure``.
    k:
        Retrieval depth. If ``None``, defaults to the max ``@N`` cutoff across
        *metrics* (cutoffless metrics contribute :data:`_DEFAULT_K`).

    Returns
    -------
    dict[str, float]
        One entry per input spec string, keyed by the *caller's* string (not
        ir_measures' canonical repr — ``"Recall@10"`` stays ``"Recall@10"``).

    Raises
    ------
    ValueError
        If a spec string cannot be parsed by ir_measures.
    """
    parsed: list[ir_measures.Measure] = [
        ir_measures.parse_measure(spec) for spec in metrics
    ]

    if k is None:
        k = _max_cutoff(parsed)

    run = _build_run(retriever, queries, k)

    evaluator = ir_measures.evaluator(parsed, qrels.qrels)
    results = evaluator.calc(run)

    # Map canonical repr -> caller's input string so the return dict preserves
    # the caller's spec spelling (e.g. "Recall@10", not ir_measures' "R@10").
    rev_map = {str(m): spec for m, spec in zip(parsed, metrics, strict=True)}
    return {rev_map[str(measure)]: float(value) for measure, value in results.aggregated.items()}
