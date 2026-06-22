"""Bootstrapped confidence intervals for retrieval metrics.

The signature feature: every metric ships as ``value ± 95% CI`` via seeded
bootstrap resampling over queries. A results table from retrieve-bench looks
visibly different from a BEIR table because every cell carries a confidence
interval.

The optimisation that makes this practical is **bootstrap the scoring, not the
retrieval**. The retriever runs once over all queries; the per-query scores
(via :func:`ir_measures.iter_calc`) are cached; each bootstrap iteration then
resamples the cached per-query value arrays and recomputes the mean — no
re-retrieval, no re-scoring with ir_measures. For ``B=1000`` this is 1000×
faster than calling :func:`~retrieve_bench.evaluate.evaluate` in a loop.

Example::

    from retrieve_bench import evaluate_with_ci
    from retrieve_bench.retrievers import BM25Retriever

    retriever = BM25Retriever(corpus)
    results = evaluate_with_ci(
        retriever, queries, qrels,
        ["RR", "Recall@10", "Recall@100"],
        n_bootstrap=1000, seed=42,
    )
    for spec, result in results.items():
        print(f"{spec}: {result.value:.4f} ± [{result.ci_low:.4f}, {result.ci_high:.4f}]")
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import ir_measures
import numpy as np

from retrieve_bench.data import Qrels, Queries
from retrieve_bench.evaluate import _build_run, _max_cutoff
from retrieve_bench.retrievers.base import Retriever


@dataclass(frozen=True)
class MetricResult:
    """A metric's point estimate with a confidence interval.

    Attributes
    ----------
    value:
        The point estimate (mean over all queries).
    ci_low:
        Lower bound of the confidence interval.
    ci_high:
        Upper bound of the confidence interval.
    """

    value: float
    ci_low: float
    ci_high: float


def _bootstrap_ci(
    per_query_values: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
    pct_low: float,
    pct_high: float,
) -> tuple[float, float, float]:
    """Bootstrap a confidence interval for the mean of *per_query_values*.

    Resamples the array with replacement ``n_bootstrap`` times, computes the
    mean of each resample, and returns ``(mean, percentile_low, percentile_high)``.

    The point estimate (``mean``) is the mean of the *original* array, not the
    mean of bootstrap means — they coincide in expectation but the original
    mean is the exact, deterministic point estimate.
    """
    point_estimate = float(per_query_values.mean())

    n = len(per_query_values)
    if n == 0:
        return point_estimate, point_estimate, point_estimate

    bootstrap_means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        bootstrap_means[i] = per_query_values[indices].mean()

    ci_low = float(np.percentile(bootstrap_means, pct_low))
    ci_high = float(np.percentile(bootstrap_means, pct_high))
    return point_estimate, ci_low, ci_high


def evaluate_with_ci(
    retriever: Retriever,
    queries: Queries,
    qrels: Qrels,
    metrics: Sequence[str],
    *,
    k: int | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, MetricResult]:
    """Score *retriever* with bootstrapped confidence intervals on all *metrics*.

    Retrieval runs once; the bootstrap resamples cached per-query scores.
    The result is deterministic given a fixed ``seed``.

    Parameters
    ----------
    retriever:
        Any object implementing the :class:`~retrieve_bench.retrievers.base.Retriever`
        protocol.
    queries:
        The query set to evaluate over.
    qrels:
        Relevance judgements.
    metrics:
        ir_measures spec strings (e.g. ``["RR", "Recall@10"]``).
    k:
        Retrieval depth. If ``None``, defaults to the max ``@N`` cutoff
        across *metrics*.
    n_bootstrap:
        Number of bootstrap resamples (default 1000).
    seed:
        RNG seed for reproducibility (default 42).
    confidence:
        Confidence level (default 0.95 → 95% CI).

    Returns
    -------
    dict[str, MetricResult]
        One entry per input spec string, keyed by the caller's string.
    """
    parsed: list[ir_measures.Measure] = [
        ir_measures.parse_measure(spec) for spec in metrics
    ]

    if k is None:
        k = _max_cutoff(parsed)

    # Build the run once — retrieval happens here, not in the bootstrap loop.
    run = _build_run(retriever, queries, k)

    # Collect per-query scores via ir_measures.iter_calc.
    rev_map = {str(m): spec for m, spec in zip(parsed, metrics, strict=True)}

    per_query: dict[str, dict[str, float]] = {spec: {} for spec in metrics}
    # iter_calc yields Metric(query_id, measure, value) namedtuples — qid first.
    for result in ir_measures.iter_calc(parsed, qrels.qrels, run):
        spec = rev_map[str(result.measure)]
        per_query[spec][result.query_id] = float(result.value)

    # Bootstrap each metric's per-query values.
    rng = np.random.default_rng(seed)
    alpha = 1.0 - confidence
    pct_low = (alpha / 2.0) * 100.0
    pct_high = (1.0 - alpha / 2.0) * 100.0

    results: dict[str, MetricResult] = {}
    for spec in metrics:
        values = np.array(list(per_query[spec].values()))
        point, ci_low, ci_high = _bootstrap_ci(
            values, rng, n_bootstrap, pct_low, pct_high
        )
        results[spec] = MetricResult(value=point, ci_low=ci_low, ci_high=ci_high)

    return results
