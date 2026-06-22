"""Tests for :func:`retrieve_bench.evaluate.evaluate`.

The core test (T1/T2) uses a hand-labelled toy set with 100 documents and 2
queries, where relevant docs sit at known ranks so MRR and Recall@{10,25,50,75,100}
can be hand-computed exactly. A ``_StaticRetriever`` returns a fixed ranked
list per query, making the run fully deterministic and model-independent.
"""

from __future__ import annotations

import pytest

from retrieve_bench.data import Qrels, Queries
from retrieve_bench.evaluate import _max_cutoff, evaluate
from retrieve_bench.retrievers.base import Hit


class _StaticRetriever:
    """A retriever that returns a pre-defined ranked list for each query."""

    def __init__(self, runs: dict[str, list[Hit]]) -> None:
        self._runs = runs
        self.last_k: int | None = None

    def search(self, query: str, k: int) -> list[Hit]:  # noqa: ARG002
        self.last_k = k
        return self._runs.get(query, [])[:k]


# ---------------------------------------------------------------------------
# T1 + T2: hand-computed MRR and Recall@{10,25,50,75,100}
# ---------------------------------------------------------------------------
#
# Toy set: 100 docs (d1..d100), 2 queries.
#
# q1 ("alpha"):
#   retriever returns d1..d100 in descending score order.
#   relevant docs: d5 (grade 1), d50 (grade 1), d100 (grade 1) — 3 total.
#
#   RR for q1: first relevant doc is d5 at rank 5 → 1/5 = 0.2
#   Recall@10:  relevant in top-10 = {d5}         → 1/3 ≈ 0.3333
#   Recall@25:  relevant in top-25 = {d5}         → 1/3 ≈ 0.3333
#   Recall@50:  relevant in top-50 = {d5, d50}    → 2/3 ≈ 0.6667
#   Recall@75:  relevant in top-75 = {d5, d50}    → 2/3 ≈ 0.6667
#   Recall@100: relevant in top-100 = {d5,d50,d100} → 3/3 = 1.0
#
# q2 ("beta"):
#   retriever returns d1..d100 in descending score order.
#   relevant docs: d1 (grade 1) — 1 total.
#
#   RR for q2: d1 at rank 1 → 1/1 = 1.0
#   Recall@k (all k): 1/1 = 1.0
#
# Aggregated (mean over 2 queries):
#   MRR    = (0.2 + 1.0) / 2              = 0.6
#   R@10   = (1/3 + 1.0) / 2              = 2/3  ≈ 0.6667
#   R@25   = same as R@10                 = 2/3  ≈ 0.6667
#   R@50   = (2/3 + 1.0) / 2              = 5/6  ≈ 0.8333
#   R@75   = same as R@50                 = 5/6  ≈ 0.8333
#   R@100  = (1.0 + 1.0) / 2              = 1.0


def _toy_100_doc_hits() -> list[Hit]:
    """d1..d100 with strictly descending scores (1.0 down to 0.01)."""
    return [Hit(doc_id=f"d{i}", score=1.0 - (i - 1) * 0.01) for i in range(1, 101)]


@pytest.fixture
def toy_setup() -> tuple[_StaticRetriever, Queries, Qrels]:
    hits = _toy_100_doc_hits()
    retriever = _StaticRetriever({"alpha": hits, "beta": hits})
    queries = Queries(queries={"q1": "alpha", "q2": "beta"})
    qrels = Qrels(
        qrels={
            "q1": {"d5": 1, "d50": 1, "d100": 1},
            "q2": {"d1": 1},
        }
    )
    return retriever, queries, qrels


def test_evaluate_mrr_and_recall_hand_computed(
    toy_setup: tuple[_StaticRetriever, Queries, Qrels],
) -> None:
    """AC1: MRR and Recall@{10,25,50,75,100} match hand-computed values."""
    retriever, queries, qrels = toy_setup
    metrics = ["RR", "Recall@10", "Recall@25", "Recall@50", "Recall@75", "Recall@100"]
    scores = evaluate(retriever, queries, qrels, metrics)

    # MRR = (0.2 + 1.0) / 2 = 0.6
    assert scores["RR"] == pytest.approx(0.6, abs=1e-9)

    # Recall@10 = Recall@25 = 2/3
    assert scores["Recall@10"] == pytest.approx(2 / 3, abs=1e-9)
    assert scores["Recall@25"] == pytest.approx(2 / 3, abs=1e-9)

    # Recall@50 = Recall@75 = 5/6
    assert scores["Recall@50"] == pytest.approx(5 / 6, abs=1e-9)
    assert scores["Recall@75"] == pytest.approx(5 / 6, abs=1e-9)

    # Recall@100 = 1.0
    assert scores["Recall@100"] == pytest.approx(1.0, abs=1e-9)

    # AC2: every key is the caller's input string (not canonical repr)
    assert set(scores.keys()) == set(metrics)


def test_evaluate_k_defaults_to_max_cutoff(
    toy_setup: tuple[_StaticRetriever, Queries, Qrels],
) -> None:
    """AC4: k defaults to the max cutoff (100 for the milestone set)."""
    retriever, queries, qrels = toy_setup
    evaluate(retriever, queries, qrels, ["RR", "Recall@100"])
    assert retriever.last_k == 100


def test_evaluate_k_defaults_when_no_cutoff(
    toy_setup: tuple[_StaticRetriever, Queries, Qrels],
) -> None:
    """AC4: metrics without a cutoff default k to _DEFAULT_K (100)."""
    retriever, queries, qrels = toy_setup
    evaluate(retriever, queries, qrels, ["RR"])
    assert retriever.last_k == 100


def test_evaluate_explicit_k_override(
    toy_setup: tuple[_StaticRetriever, Queries, Qrels],
) -> None:
    """AC4: explicit k=10 overrides the default."""
    retriever, queries, qrels = toy_setup
    evaluate(retriever, queries, qrels, ["RR", "Recall@100"], k=10)
    assert retriever.last_k == 10


# ---------------------------------------------------------------------------
# T3: arbitrary specs, error handling, tie-breaking
# ---------------------------------------------------------------------------


def test_evaluate_arbitrary_specs(
    toy_setup: tuple[_StaticRetriever, Queries, Qrels],
) -> None:
    """AC3: arbitrary ir_measures spec strings are accepted and keyed correctly."""
    retriever, queries, qrels = toy_setup
    scores = evaluate(retriever, queries, qrels, ["P@1", "nDCG@10"])
    assert set(scores.keys()) == {"P@1", "nDCG@10"}
    # Values are in [0, 1] for standard IR metrics
    for v in scores.values():
        assert 0.0 <= v <= 1.0


def test_evaluate_unknown_spec_raises() -> None:
    """AC3: an unparseable spec string raises a clear error."""
    retriever = _StaticRetriever({"q": []})
    queries = Queries(queries={"q1": "q"})
    qrels = Qrels(qrels={"q1": {"d1": 1}})
    with pytest.raises((ValueError, Exception), match="."):
        evaluate(retriever, queries, qrels, ["BogusMetric@10"])


def test_evaluate_tie_breaking_deterministic() -> None:
    """AC4: _build_run re-sorts by (-score, doc_id) for deterministic ordering.

    Python dicts preserve insertion order (3.7+), so the run dict's key order
    reflects the re-sort. When two docs have identical scores, the doc_id
    ascending order wins — making the run reproducible regardless of the
    retriever's own internal tie ordering.
    """
    from retrieve_bench.evaluate import _build_run

    # Retriever returns docs in non-alphabetical order with a score tie.
    hits = [
        Hit(doc_id="z_doc", score=0.5),
        Hit(doc_id="a_doc", score=0.5),
        Hit(doc_id="m_doc", score=0.9),
    ]
    retriever = _StaticRetriever({"q": hits})
    queries = Queries(queries={"q1": "q"})
    run = _build_run(retriever, queries, k=3)

    # Re-sorted: m_doc (0.9), a_doc (0.5), z_doc (0.5) — ties broken by doc_id
    assert list(run["q1"].keys()) == ["m_doc", "a_doc", "z_doc"]

    # Truncation respects the re-sort: k=2 returns z_doc,a_doc from the
    # retriever; re-sorted by doc_id they become a_doc, z_doc.
    run2 = _build_run(_StaticRetriever({"q": hits}), queries, k=2)
    assert list(run2["q1"].keys()) == ["a_doc", "z_doc"]


# ---------------------------------------------------------------------------
# _max_cutoff unit test
# ---------------------------------------------------------------------------


def test_max_cutoff_mixed() -> None:
    """_max_cutoff returns the max @N, defaulting cutoffless metrics to 100."""
    import ir_measures

    parsed = [ir_measures.parse_measure(s) for s in ["RR", "Recall@50", "nDCG@10"]]
    assert _max_cutoff(parsed) == 100  # RR contributes default 100, max(100,50,10)


def test_max_cutoff_all_have_cutoff() -> None:
    """When all metrics have cutoffs, the max is used (no default inflation)."""
    import ir_measures

    parsed = [ir_measures.parse_measure(s) for s in ["Recall@10", "nDCG@25"]]
    assert _max_cutoff(parsed) == 25
