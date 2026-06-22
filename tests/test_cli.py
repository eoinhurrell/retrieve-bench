"""Smoke tests for the retrieve-bench CLI."""

from typer.testing import CliRunner

from retrieve_bench.cli import app

runner = CliRunner()


def test_cli_help_lists_stub_commands() -> None:
    """`retrieve-bench --help` exits 0 and advertises both stub subcommands."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "evaluate" in result.stdout
    assert "generate-qrels" in result.stdout


def test_evaluate_stub_prints_notice() -> None:
    """The evaluate stub prints its v0.1.0 notice and exits 0."""
    result = runner.invoke(app, ["evaluate"])
    assert result.exit_code == 0
    assert "coming in v0.1.0" in result.stdout


def test_generate_qrels_stub_prints_notice() -> None:
    """The generate-qrels stub prints its v0.1.0 notice and exits 0."""
    result = runner.invoke(app, ["generate-qrels"])
    assert result.exit_code == 0
    assert "coming in v0.1.0" in result.stdout
