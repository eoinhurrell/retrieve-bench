"""Tests for bootstrapped confidence intervals (:mod:`retrieve_bench.bootstrap`).

Covers all five acceptance criteria:

* AC1: CI brackets the point estimate on a toy set.
* AC2: Deterministic — same seed → bit-for-bit identical CIs.
* AC3: Known-distribution recovery (degenerate → point CI; Bernoulli → non-trivial).
* AC4: Point-estimate ``value`` matches :func:`~retrieve_bench.evaluate.evaluate`.
* AC5: Retrieval runs once (not ``n_bootstrap`` times per query).
"""

from __future__ import annotations

import pytest

from retrieve_bench.bootstrap import MetricResult, evaluate_with_ci
from retrieve_bench.data import Qrels, Queries
from retrieve_bench.evaluate import evaluate
from retrieve_bench.retrievers.base import Hit


class _CountingRetriever:
    """A retriever that returns a pre-defined ranked list and counts search calls.

    The call count lets AC5 assert that the bootstrap loop does not re-retrieve.
    """

    def __init__(self, runs: dict[str, list[Hit]]) -> None:
        self._runs = runs
        self.search_count: int = 0

    def search(self, query: str, k: int) -> list[Hit]:  # noqa: ARG002
        self.search_count += 1
        return self._runs.get(query, [])[:k]


# ---------------------------------------------------------------------------
# Shared toy set: 50 docs, 2 queries — same structure as test_evaluate.py
# but small enough that bootstrap behaviour is easy to reason about.
# ---------------------------------------------------------------------------


def _toy_hits() -> list[Hit]:
    """d1..d50 with strictly descending scores."""
    return [Hit(doc_id=f"d{i}", score=1.0 - (i - 1) * 0.01) for i in range(1, 51)]


@pytest.fixture
def toy_setup() -> tuple[_CountingRetriever, Queries, Qrels]:
    hits = _toy_hits()
    retriever = _CountingRetriever({"alpha": hits, "beta": hits})
    queries = Queries(queries={"q1": "alpha", "q2": "beta"})
    qrels = Qrels(
        qrels={
            "q1": {"d5": 1, "d50": 1},
            "q2": {"d1": 1},
        }
    )
    return retriever, queries, qrels


# ---------------------------------------------------------------------------
# T1: evaluate_with_ci returns MetricResult with value matching evaluate (AC4)
# ---------------------------------------------------------------------------


def test_value_matches_evaluate(
    toy_setup: tuple[_CountingRetriever, Queries, Qrels],
) -> None:
    """AC4: the point-estimate value field matches evaluate() for the same inputs."""
    retriever, queries, qrels = toy_setup
    metrics = ["RR", "Recall@10", "Recall@25", "Recall@50"]

    point = evaluate(retriever, queries, qrels, metrics)
    ci = evaluate_with_ci(
        retriever, queries, qrels, metrics, n_bootstrap=500, seed=42
    )

    assert set(ci.keys()) == set(metrics)
    for spec in metrics:
        assert isinstance(ci[spec], MetricResult)
        assert ci[spec].value == pytest.approx(point[spec], abs=1e-9)


# ---------------------------------------------------------------------------
# T2: CI brackets the point estimate + determinism (AC1, AC2)
# ---------------------------------------------------------------------------


def test_ci_brackets_point_estimate(
    toy_setup: tuple[_CountingRetriever, Queries, Qrels],
) -> None:
    """AC1: ci_low <= value <= ci_high for every metric."""
    retriever, queries, qrels = toy_setup
    ci = evaluate_with_ci(
        retriever,
        queries,
        qrels,
        ["RR", "Recall@10", "Recall@50"],
        n_bootstrap=1000,
        seed=42,
    )
    for spec, result in ci.items():
        assert result.ci_low <= result.value + 1e-12, f"{spec}: ci_low > value"
        assert result.ci_high >= result.value - 1e-12, f"{spec}: ci_high < value"


def test_determinism_same_seed(
    toy_setup: tuple[_CountingRetriever, Queries, Qrels],
) -> None:
    """AC2: same seed → bit-for-bit identical CIs."""
    retriever, queries, qrels = toy_setup
    metrics = ["RR", "Recall@10", "Recall@50"]

    run1 = evaluate_with_ci(
        retriever, queries, qrels, metrics, n_bootstrap=500, seed=99
    )
    run2 = evaluate_with_ci(
        retriever, queries, qrels, metrics, n_bootstrap=500, seed=99
    )

    for spec in metrics:
        assert run1[spec].value == run2[spec].value
        assert run1[spec].ci_low == run2[spec].ci_low
        assert run1[spec].ci_high == run2[spec].ci_high


def test_different_seed_may_differ() -> None:
    """Different seeds produce (almost certainly) different CIs — sanity check.

    Uses 20 queries with varied per-query RR values so the bootstrap
    distribution is continuous enough that percentile estimates vary
    across seeds. (With only 2 queries the distribution is degenerate:
    means can only take 3 values, so the percentiles are seed-invariant.)
    """
    # 20 queries: relevant doc at ranks 1..20 → RR = 1/rank (varied, continuous).
    queries_dict: dict[str, str] = {}
    qrels_dict: dict[str, dict[str, int]] = {}
    runs: dict[str, list[Hit]] = {}
    for i in range(1, 21):
        qid = f"q{i}"
        queries_dict[qid] = qid
        # Relevant doc at rank i: d1 at position i, others before it.
        hits = [Hit(doc_id=f"d{j}", score=1.0 - (j - 1) * 0.01) for j in range(1, 51)]
        runs[qid] = hits
        qrels_dict[qid] = {f"d{i}": 1}

    retriever = _CountingRetriever(runs)
    queries = Queries(queries=queries_dict)
    qrels = Qrels(qrels=qrels_dict)

    run1 = evaluate_with_ci(
        retriever, queries, qrels, ["RR"], n_bootstrap=500, seed=1
    )
    run2 = evaluate_with_ci(
        retriever, queries, qrels, ["RR"], n_bootstrap=500, seed=2
    )

    # The point estimate is the same (deterministic).
    assert run1["RR"].value == run2["RR"].value
    # With 20 queries and B=500, different seeds produce different CI bounds
    # with overwhelming probability.
    assert (
        run1["RR"].ci_low != run2["RR"].ci_low
        or run1["RR"].ci_high != run2["RR"].ci_high
    )


# ---------------------------------------------------------------------------
# T3: Known-distribution recovery (AC3)
# ---------------------------------------------------------------------------


def test_degenerate_ci_is_point() -> None:
    """AC3: identical per-query values → CI is a single point.

    When every query has the same score, every bootstrap resample has the same
    mean, so the CI collapses to [value, value].
    """
    # 10 queries, each with the relevant doc at rank 2 → RR = 0.5 for all.
    hits = [Hit(doc_id=f"d{i}", score=1.0 - (i - 1) * 0.01) for i in range(1, 21)]
    retriever = _CountingRetriever({f"q{i}": hits for i in range(10)})
    queries = Queries(queries={f"q{i}": f"q{i}" for i in range(10)})
    qrels = Qrels(qrels={f"q{i}": {"d2": 1} for i in range(10)})

    ci = evaluate_with_ci(
        retriever, queries, qrels, ["RR"], n_bootstrap=1000, seed=42
    )

    assert ci["RR"].value == pytest.approx(0.5, abs=1e-9)
    assert ci["RR"].ci_low == pytest.approx(0.5, abs=1e-9)
    assert ci["RR"].ci_high == pytest.approx(0.5, abs=1e-9)


def test_bernoulli_ci_nontrivial() -> None:
    """AC3: a Bernoulli-like distribution → CI brackets 0.5 and has width.

    20 queries: 10 with relevant doc at rank 1 (RR=1.0), 10 with it at a very
    high rank (RR≈0). Mean RR ≈ 0.5. The bootstrap CI should bracket 0.5 and
    have non-zero width.
    """
    # "Good": relevant doc d1 at rank 1 → RR=1.0.
    hits_good = [Hit(doc_id="d1", score=1.0)] + [
        Hit(doc_id=f"d{i}", score=1.0 - i * 0.01) for i in range(2, 51)
    ]
    # "Bad": relevant doc d1 not retrieved at all → RR=0.0.
    hits_bad = [
        Hit(doc_id=f"d{i}", score=1.0 - (i - 1) * 0.01) for i in range(2, 51)
    ]

    runs: dict[str, list[Hit]] = {}
    queries_dict: dict[str, str] = {}
    qrels_dict: dict[str, dict[str, int]] = {}
    for i in range(10):
        runs[f"good{i}"] = hits_good
        queries_dict[f"good{i}"] = f"good{i}"
        qrels_dict[f"good{i}"] = {"d1": 1}
    for i in range(10):
        runs[f"bad{i}"] = hits_bad
        queries_dict[f"bad{i}"] = f"bad{i}"
        qrels_dict[f"bad{i}"] = {"d1": 1}

    retriever = _CountingRetriever(runs)
    queries = Queries(queries=queries_dict)
    qrels = Qrels(qrels=qrels_dict)

    ci = evaluate_with_ci(
        retriever, queries, qrels, ["RR"], n_bootstrap=2000, seed=42
    )

    assert ci["RR"].value == pytest.approx(0.5, abs=1e-9)
    assert ci["RR"].ci_low < ci["RR"].value, "CI must have non-zero width below"
    assert ci["RR"].ci_high > ci["RR"].value, "CI must have non-zero width above"
    assert ci["RR"].ci_low >= 0.0, "RR CI low must be non-negative"
    assert ci["RR"].ci_high <= 1.0, "RR CI high must not exceed 1.0"


# ---------------------------------------------------------------------------
# AC5: retrieval runs once (not n_bootstrap times)
# ---------------------------------------------------------------------------


def test_retrieval_runs_once(
    toy_setup: tuple[_CountingRetriever, Queries, Qrels],
) -> None:
    """AC5: the bootstrap does not re-retrieve — search_count == n_queries."""
    retriever, queries, qrels = toy_setup
    evaluate_with_ci(
        retriever,
        queries,
        qrels,
        ["RR", "Recall@10"],
        n_bootstrap=1000,
        seed=42,
    )
    # 2 queries → exactly 2 search calls, not 2 × 1000.
    assert retriever.search_count == len(queries.queries)
