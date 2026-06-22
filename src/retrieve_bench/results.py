"""Multi-pipeline results aggregation with markdown rendering.

:class:`Results` collects ``metric ± CI`` scores across multiple retrieval
pipelines and renders a screenshot-ready markdown comparison table. This is
the visible artifact that demonstrates both signature features at once: the
``±`` cells (RB-010 bootstrapped CIs) and the hybrid row (RB-008's Pipeline).

Each pipeline's scores are a ``dict[str, MetricResult]`` (metric spec → point
estimate + CI), as returned by :func:`retrieve_bench.bootstrap.evaluate_with_ci`.
The table renders pipelines as rows and metrics as columns, with each cell
formatted as ``value ± half_width`` — the signature look that makes a
retrieve-bench table visibly different from a BEIR table.

Example::

    from retrieve_bench.bootstrap import evaluate_with_ci, MetricResult
    from retrieve_bench.results import Results

    results = Results()
    results.add("BM25", evaluate_with_ci(bm25, queries, qrels, ["RR", "Recall@10"]))
    results.add("Dense", evaluate_with_ci(dense, queries, qrels, ["RR", "Recall@10"]))
    results.add("Hybrid", evaluate_with_ci(pipeline, queries, qrels, ["RR", "Recall@10"]))
    print(results.to_markdown())
"""

from __future__ import annotations

from retrieve_bench.bootstrap import MetricResult

#: Rendered when a pipeline has no result for a given metric column.
_MISSING = "—"


class Results:
    """Aggregate ``metric ± CI`` scores across multiple pipelines.

    Pipelines are added by name; each carries a ``dict[str, MetricResult]``
    (metric spec → ``(value, ci_low, ci_high)``). Column order follows the
    insertion order of metrics in the first pipeline that defines them;
    subsequent pipelines that introduce new metrics append columns. A pipeline
    missing a metric renders :data:`_MISSING` in that cell.
    """

    def __init__(
        self,
        data: dict[str, dict[str, MetricResult]] | None = None,
    ) -> None:
        """Initialise, optionally with pre-built pipeline results.

        Parameters
        ----------
        data:
            A mapping of pipeline name → metric results. If given, pipelines
            are added in dict insertion order.
        """
        self._data: dict[str, dict[str, MetricResult]] = {}
        if data is not None:
            for name, metrics in data.items():
                self.add(name, metrics)

    def add(self, name: str, metrics: dict[str, MetricResult]) -> None:
        """Add a pipeline's results under *name*.

        Parameters
        ----------
        name:
            Pipeline label (e.g. ``"BM25"``, ``"Hybrid (RRF)"``).
        metrics:
            Metric spec → :class:`MetricResult` mapping, as returned by
            :func:`~retrieve_bench.bootstrap.evaluate_with_ci`.
        """
        self._data[name] = dict(metrics)

    def to_markdown(self, decimals: int = 3) -> str:
        """Render the comparison table as GitHub-flavoured markdown.

        Each cell is ``value ± half_width`` where
        ``half_width = (ci_high - ci_low) / 2``, formatted to *decimals* places.
        Pipelines missing a metric render :data:`_MISSING`.

        Parameters
        ----------
        decimals:
            Number of decimal places for values and half-widths (default 3).

        Returns
        -------
        str
            A markdown table string.
        """
        if not self._data:
            return "| Pipeline | (no metrics) |\n|---|---|\n"

        # Column order: metrics in first-pipeline insertion order, then any
        # new metrics introduced by later pipelines (also in insertion order).
        columns: list[str] = []
        seen: set[str] = set()
        for metrics in self._data.values():
            for spec in metrics:
                if spec not in seen:
                    columns.append(spec)
                    seen.add(spec)

        fmt = f"{{:.{decimals}f}}"

        def _cell(spec: str, metrics: dict[str, MetricResult]) -> str:
            if spec not in metrics:
                return _MISSING
            mr = metrics[spec]
            half_width = (mr.ci_high - mr.ci_low) / 2.0
            return f"{fmt.format(mr.value)} ± {fmt.format(half_width)}"

        # Build header.
        header_cells = ["Pipeline"] + columns
        separator_cells = ["---"] * len(header_cells)

        lines = [
            "| " + " | ".join(header_cells) + " |",
            "| " + " | ".join(separator_cells) + " |",
        ]

        # Build rows.
        for name, metrics in self._data.items():
            row_cells = [name] + [_cell(spec, metrics) for spec in columns]
            lines.append("| " + " | ".join(row_cells) + " |")

        return "\n".join(lines) + "\n"
