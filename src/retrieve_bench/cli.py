"""Command-line interface for retrieve-bench.

Two subcommands are reserved as stubs for the upcoming v0.1.0 release:
``evaluate`` and ``generate-qrels``. Their bodies will be implemented in
follow-up tickets; for now each prints a notice and exits.
"""

from __future__ import annotations

import typer

app = typer.Typer(
    name="retrieve-bench",
    help="An opinionated, vendor-neutral toolkit for evaluating retrieval systems.",
    no_args_is_help=True,
)


@app.command()
def evaluate() -> None:
    """Evaluate a retrieval system against a benchmark."""
    typer.secho(
        "evaluate is coming in v0.1.0.",
        fg=typer.colors.YELLOW,
    )
    raise typer.Exit(code=0)


@app.command(name="generate-qrels")
def generate_qrels() -> None:
    """Generate relevance judgements (qrels) from a corpus."""
    typer.secho(
        "generate-qrels is coming in v0.1.0.",
        fg=typer.colors.YELLOW,
    )
    raise typer.Exit(code=0)


if __name__ == "__main__":
    app()
