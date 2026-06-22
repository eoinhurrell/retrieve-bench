"""Tests for the Results markdown comparison table (:mod:`retrieve_bench.results`).

Covers both acceptance criteria:

* AC1: Multi-pipeline comparison table renders with ``± `` cells.
* AC2: Snapshot/golden-file test on the rendered markdown (deterministic toy input).
"""

from __future__ import annotations

from retrieve_bench.bootstrap import MetricResult
from retrieve_bench.results import Results


def _mr(value: float, ci_low: float, ci_high: float) -> MetricResult:
    """Concise constructor for hand-built MetricResults in tests."""
    return MetricResult(value=value, ci_low=ci_low, ci_high=ci_high)


# ---------------------------------------------------------------------------
# AC1: table renders with ± cells
# ---------------------------------------------------------------------------


def test_to_markdown_has_plus_minus_cells() -> None:
    """to_markdown produces cells in the 'value ± half_width' format."""
    results = Results()
    results.add("BM25", {
        "RR": _mr(0.636, 0.600, 0.672),
        "Recall@10": _mr(0.774, 0.740, 0.808),
    })
    md = results.to_markdown()
    # Half-width = (0.672 - 0.600) / 2 = 0.036
    assert "0.636 ± 0.036" in md
    # Half-width = (0.808 - 0.740) / 2 = 0.034
    assert "0.774 ± 0.034" in md


def test_to_markdown_missing_metric_shows_dash() -> None:
    """A pipeline lacking a metric that another has renders '—'."""
    results = Results()
    results.add("BM25", {"RR": _mr(0.636, 0.600, 0.672), "Recall@10": _mr(0.774, 0.740, 0.808)})
    results.add("Dense", {"RR": _mr(0.611, 0.575, 0.647)})
    md = results.to_markdown()
    # Dense row should have '—' in the Recall@10 column
    dense_line = [line for line in md.splitlines() if line.startswith("| Dense")][0]
    assert "—" in dense_line


def test_to_markdown_has_header_and_separator() -> None:
    """Output is valid markdown: header row + separator + data rows."""
    results = Results()
    results.add("BM25", {"RR": _mr(0.636, 0.600, 0.672)})
    md = results.to_markdown()
    lines = md.strip().splitlines()
    assert lines[0] == "| Pipeline | RR |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| BM25 | 0.636 ± 0.036 |"


def test_to_markdown_column_order_follows_first_pipeline() -> None:
    """Columns follow the insertion order of the first pipeline's metrics."""
    results = Results()
    results.add("BM25", {"RR": _mr(0.6, 0.5, 0.7), "Recall@100": _mr(0.8, 0.7, 0.9)})
    results.add("Dense", {"Recall@100": _mr(0.9, 0.8, 1.0), "RR": _mr(0.5, 0.4, 0.6)})
    md = results.to_markdown()
    header = md.splitlines()[0]
    # RR should come before Recall@100 (BM25's insertion order)
    assert header.index("RR") < header.index("Recall@100")


def test_to_markdown_decimals_configurable() -> None:
    """The decimals parameter controls precision."""
    results = Results()
    results.add("X", {"RR": _mr(0.63556, 0.60004, 0.67108)})
    md_default = results.to_markdown()
    md_4dp = results.to_markdown(decimals=4)
    assert "0.636 ± 0.036" in md_default
    assert "0.6356 ± 0.0355" in md_4dp


def test_to_markdown_empty_results() -> None:
    """An empty Results renders a minimal placeholder table."""
    md = Results().to_markdown()
    assert "no metrics" in md


def test_results_from_constructor_dict() -> None:
    """Results can be built directly from a dict of named results."""
    data = {
        "BM25": {"RR": _mr(0.636, 0.600, 0.672)},
        "Dense": {"RR": _mr(0.611, 0.575, 0.647)},
    }
    results = Results(data)
    md = results.to_markdown()
    assert "BM25" in md
    assert "Dense" in md
    assert "0.636 ± 0.036" in md
    assert "0.611 ± 0.036" in md


# ---------------------------------------------------------------------------
# AC2: snapshot / golden-file test (deterministic toy input)
# ---------------------------------------------------------------------------

#: The canonical toy dataset for snapshot testing. Three pipelines (BM25,
#: Dense, Hybrid) × three metrics (RR, Recall@10, Recall@100), with realistic
#: SciFact-shaped numbers. No network, no models — pure hand-constructed
#: MetricResult values. The half-widths are intentionally asymmetric to verify
#: the (ci_high - ci_low)/2 formula.
_SNAPSHOT_DATA: dict[str, dict[str, MetricResult]] = {
    "BM25": {
        "RR": MetricResult(value=0.636, ci_low=0.600, ci_high=0.672),
        "Recall@10": MetricResult(value=0.774, ci_low=0.740, ci_high=0.808),
        "Recall@100": MetricResult(value=0.876, ci_low=0.850, ci_high=0.902),
    },
    "Dense": {
        "RR": MetricResult(value=0.611, ci_low=0.575, ci_high=0.647),
        "Recall@10": MetricResult(value=0.783, ci_low=0.750, ci_high=0.816),
        "Recall@100": MetricResult(value=0.925, ci_low=0.905, ci_high=0.945),
    },
    "Hybrid (RRF)": {
        "RR": MetricResult(value=0.658, ci_low=0.622, ci_high=0.694),
        "Recall@10": MetricResult(value=0.801, ci_low=0.770, ci_high=0.832),
        "Recall@100": MetricResult(value=0.930, ci_low=0.910, ci_high=0.950),
    },
}

#: The expected markdown output — the golden file. Pinned so any format change
# is intentional and visible in the diff.
_EXPECTED_MARKDOWN = """\
| Pipeline | RR | Recall@10 | Recall@100 |
| --- | --- | --- | --- |
| BM25 | 0.636 ± 0.036 | 0.774 ± 0.034 | 0.876 ± 0.026 |
| Dense | 0.611 ± 0.036 | 0.783 ± 0.033 | 0.925 ± 0.020 |
| Hybrid (RRF) | 0.658 ± 0.036 | 0.801 ± 0.031 | 0.930 ± 0.020 |
"""


def test_snapshot_markdown_matches_golden_file() -> None:
    """The rendered markdown for the canonical toy data matches the pinned golden string.

    This is the screenshot-ready artifact proof: a three-pipeline comparison
    (BM25 vs Dense vs Hybrid RRF) across three metrics, each cell carrying
    a bootstrapped ± CI. If this test fails, the format changed — review
    whether the change is intentional before updating the snapshot.
    """
    results = Results(_SNAPSHOT_DATA)
    md = results.to_markdown()
    assert md == _EXPECTED_MARKDOWN
