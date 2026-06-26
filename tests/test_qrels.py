"""Tests for document-driven qrels generation (RB-022).

Covers: three query styles, conceptual overlap filter (rejection +
regeneration), resumability (cache pre-seed), cache round-trip, error
handling (parse failure skip). All tests use a canned client — no real network
or LLM calls.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from retrieve_bench.data import Corpus, Doc
from retrieve_bench.io import load_beir
from retrieve_bench.llm import _parse_query, _strip_fences
from retrieve_bench.qrels import (
    STYLES,
    _load_cache,
    _overlap,
    _tokenize,
    generate_qrels,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _toy_corpus() -> Corpus:
    """A 3-doc corpus for deterministic testing."""
    return Corpus(
        docs={
            "doc001": Doc(
                title="System boundaries are chosen, not given",
                text=(
                    "# System boundaries are chosen, not given\n"
                    "There is no objectively correct boundary around a system. "
                    "Meadows warns that the most common modelling error is "
                    "drawing the boundary too tightly."
                ),
            ),
            "doc002": Doc(
                title="Bounded rationality",
                text=(
                    "# Bounded rationality\n"
                    "Each actor can only see their immediate part of the system. "
                    "The tragedy of the commons is a predictable outcome."
                ),
            ),
            "doc003": Doc(
                title="Feedback loops",
                text=(
                    "# Feedback loops are engines of system behaviour\n"
                    "Balancing loops seek equilibrium while reinforcing loops "
                    "amplify change."
                ),
            ),
        }
    )


class _CannedClient:
    """A canned client that returns predetermined queries.

    Returns ``canned[doc_text]`` if the doc text matches a key, else the
    ``default`` query. Mimics ``LLMClient.generate_query``'s signature.
    """

    def __init__(
        self,
        canned: dict[str, str] | None = None,
        default: str = "default query about things",
    ) -> None:
        self._canned = canned or {}
        self._default = default
        self.call_count = 0

    def generate_query(self, prompt_template: str, text: str) -> str:
        self.call_count += 1
        return self._canned.get(text, self._default)


class _EmptyClient:
    """A client that always returns an empty query (parse failure)."""

    def generate_query(self, prompt_template: str, text: str) -> str:
        return ""


# ---------------------------------------------------------------------------
# Core generation tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("style", STYLES)
def test_generate_qrels_all_styles_produce_valid_qrels(tmp_path: Path, style: str) -> None:
    """Each style produces one query per doc, with qrels pointing at the source doc."""
    corpus = _toy_corpus()
    client = _CannedClient(default=f"a {style} style query about systems")
    cache_dir = tmp_path / "cache"

    result = generate_qrels(corpus, client, style=style, cache_dir=cache_dir)

    assert result.n_generated == 3
    assert result.n_skipped == 0
    assert len(result.queries.queries) == 3
    assert len(result.qrels.qrels) == 3

    # Each qid maps to exactly its source doc.
    for qid, qrel in result.qrels.qrels.items():
        assert len(qrel) == 1
        doc_id = list(qrel.keys())[0]
        assert qrel[doc_id] == 1
        assert f"q{doc_id}" == qid


def test_generate_qrels_keyword_queries_present(tmp_path: Path) -> None:
    """Keyword style uses the note's own vocabulary in the generated query."""
    corpus = Corpus(
        docs={
            "d1": Doc(title="ML Basics", text="Machine learning is a subset of AI."),
        }
    )
    client = _CannedClient(default="machine learning AI basics")
    result = generate_qrels(corpus, client, style="keyword", cache_dir=tmp_path / "c")

    assert result.n_generated == 1
    query = list(result.queries.queries.values())[0]
    assert "machine learning" in query.lower()


# ---------------------------------------------------------------------------
# Conceptual overlap filter
# ---------------------------------------------------------------------------


def test_conceptual_overlap_filter_rejects_high_overlap(tmp_path: Path) -> None:
    """A conceptual query with high token overlap is regenerated; if still high, skipped."""
    corpus = _toy_corpus()

    # Return the note's own text as the query — guaranteed maximum overlap.
    class _EchoClient:
        def generate_query(self, prompt_template: str, text: str) -> str:
            return text

    result = generate_qrels(
        corpus,
        _EchoClient(),
        style="conceptual",
        cache_dir=tmp_path / "c",
        max_overlap=0.1,
        max_retries=2,
    )

    # All queries are high-overlap (same text as the doc), so all docs are skipped.
    assert result.n_generated == 0
    assert result.n_skipped == 3


def test_conceptual_overlap_filter_accepts_low_overlap(tmp_path: Path) -> None:
    """A conceptual query with low token overlap is accepted."""
    corpus = _toy_corpus()
    # Deliberately disjoint vocabulary from the notes.
    client = _CannedClient(default="how do containers self-organise autonomously")
    result = generate_qrels(
        corpus,
        client,
        style="conceptual",
        cache_dir=tmp_path / "c",
        max_overlap=0.3,
    )
    assert result.n_generated == 3
    assert result.n_skipped == 0


def test_conceptual_overlap_filter_regen_then_accept(tmp_path: Path) -> None:
    """If the first query is high-overlap but a later retry is low, it's accepted."""
    corpus = Corpus(
        docs={
            "d1": Doc(title="Network Effects", text="Network effects drive platform growth."),
        }
    )

    class _RegenClient:
        """Returns high-overlap on first call, low-overlap on second."""

        def __init__(self) -> None:
            self.calls = 0

        def generate_query(self, prompt_template: str, text: str) -> str:
            self.calls += 1
            if self.calls == 1:
                return "network effects platform growth"
            return "how do marketplaces compound their reach"

    client = _RegenClient()
    result = generate_qrels(
        corpus,
        client,
        style="conceptual",
        cache_dir=tmp_path / "c",
        max_overlap=0.3,
        max_retries=3,
    )
    assert result.n_generated == 1
    assert result.n_skipped == 0
    assert client.calls == 2  # one rejected, one accepted


def test_non_conceptual_styles_skip_overlap_filter(tmp_path: Path) -> None:
    """Keyword and paraphrase styles do NOT apply the overlap filter."""
    corpus = _toy_corpus()
    # Query identical to doc text would be rejected by conceptual; here it's fine.
    client = _CannedClient(default="system boundaries chosen given feedback loops")
    for style in ("keyword", "paraphrase"):
        result = generate_qrels(corpus, client, style=style, cache_dir=tmp_path / f"c_{style}")
        assert result.n_generated == 3
        assert result.n_skipped == 0


# ---------------------------------------------------------------------------
# Resumability
# ---------------------------------------------------------------------------


def test_resumability_skips_cached_docs(tmp_path: Path) -> None:
    """Pre-seeded cache entries are loaded and their docs are not re-generated."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    # Pre-seed doc001 in the conceptual cache.
    cache_file = cache_dir / "conceptual.jsonl"
    cache_file.write_text(
        json.dumps({"qid": "qdoc001", "query": "cached query", "doc_id": "doc001"}) + "\n",
        encoding="utf-8",
    )

    corpus = _toy_corpus()
    client = _CannedClient(default="fresh disjoint query about markets")

    result = generate_qrels(
        corpus, client, style="conceptual", cache_dir=cache_dir, max_overlap=0.9
    )

    assert result.n_generated == 3
    # doc001 loaded from cache; only doc002/doc003 called the client (2 calls).
    assert client.call_count == 2
    # doc001's query is the cached one, not the fresh default.
    assert result.queries.queries["qdoc001"] == "cached query"


def test_resumability_cache_appended(tmp_path: Path) -> None:
    """After generation, the cache file contains all generated triples."""
    cache_dir = tmp_path / "cache"
    corpus = _toy_corpus()
    client = _CannedClient(default="query about systems thinking")

    generate_qrels(corpus, client, style="keyword", cache_dir=cache_dir)

    cache_file = cache_dir / "keyword.jsonl"
    assert cache_file.exists()
    lines = cache_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 3
    for line in lines:
        obj = json.loads(line)
        assert "qid" in obj
        assert "query" in obj
        assert "doc_id" in obj


def test_load_cache_malformed_line_skipped(tmp_path: Path) -> None:
    """Malformed cache lines are skipped + logged, not fatal."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cache_file = cache_dir / "conceptual.jsonl"
    cache_file.write_text(
        json.dumps({"qid": "q1", "query": "good", "doc_id": "d1"}) + "\n"
        "{not valid json\n"
        "\n",
        encoding="utf-8",
    )
    loaded = _load_cache("conceptual", cache_dir)
    assert "d1" in loaded
    assert len(loaded) == 1  # malformed line skipped


# ---------------------------------------------------------------------------
# BEIR round-trip
# ---------------------------------------------------------------------------


def test_generate_qrels_beir_roundtrip(tmp_path: Path) -> None:
    """The generated dataset round-trips through save_beir / load_beir."""
    from retrieve_bench.io import save_beir

    corpus = _toy_corpus()
    client = _CannedClient(default="query about systems")
    result = generate_qrels(corpus, client, style="paraphrase", cache_dir=tmp_path / "c")

    out_dir = tmp_path / "dataset"
    save_beir(out_dir, corpus, result.queries, result.qrels)

    loaded_corpus, loaded_queries, loaded_qrels = load_beir(out_dir)
    assert loaded_corpus == corpus
    assert loaded_queries == result.queries
    assert loaded_qrels == result.qrels


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_parse_failure_skips_doc(tmp_path: Path) -> None:
    """If the client returns an empty query (parse failure), the doc is skipped."""
    corpus = _toy_corpus()
    client = _EmptyClient()
    result = generate_qrels(corpus, client, style="keyword", cache_dir=tmp_path / "c")
    assert result.n_generated == 0
    assert result.n_skipped == 3


def test_client_exception_does_not_raise(tmp_path: Path) -> None:
    """If the client raises, it's caught and the query is empty (doc skipped)."""
    corpus = _toy_corpus()

    class _ExplodingClient:
        def generate_query(self, prompt_template: str, text: str) -> str:
            raise RuntimeError("boom")

    result = generate_qrels(
        corpus, _ExplodingClient(), style="keyword", cache_dir=tmp_path / "c"
    )
    assert result.n_generated == 0
    assert result.n_skipped == 3


def test_unknown_style_raises_valueerror(tmp_path: Path) -> None:
    corpus = _toy_corpus()
    client = _CannedClient()
    with pytest.raises(ValueError, match="Unknown style"):
        generate_qrels(corpus, client, style="bogus", cache_dir=tmp_path / "c")


# ---------------------------------------------------------------------------
# Overlap metric unit tests
# ---------------------------------------------------------------------------


def test_tokenize_basic() -> None:
    tokens = _tokenize("System Boundaries ARE Chosen")
    assert "system" in tokens
    assert "boundaries" in tokens
    assert "chosen" in tokens
    # Tokens ≤2 chars are dropped.
    assert "a" not in tokens


def test_overlap_identical_text() -> None:
    text = "system boundaries are chosen"
    assert _overlap(text, text) == 1.0


def test_overlap_disjoint_text() -> None:
    assert _overlap("alpha beta gamma", "delta epsilon zeta") == 0.0


def test_overlap_partial() -> None:
    overlap = _overlap("system boundaries models", "system feedback loops models")
    assert 0.0 < overlap < 1.0


def test_overlap_empty_text() -> None:
    assert _overlap("", "some text") == 0.0
    assert _overlap("some text", "") == 0.0


# ---------------------------------------------------------------------------
# Prompt template tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("style", STYLES)
def test_prompt_templates_render(style: str) -> None:
    """Each style's prompt template renders without error for a toy doc."""
    from retrieve_bench.qrels import _PROMPTS

    template = _PROMPTS[style]
    rendered = template.format(doc_text="This is a test note about systems.")
    assert isinstance(rendered, str)
    assert len(rendered) > 0
    # All templates ask for a JSON query output.
    assert '"query"' in rendered


# ---------------------------------------------------------------------------
# _parse_query tests (from llm.py, exercised via the public generate path)
# ---------------------------------------------------------------------------


def test_parse_query_clean_json() -> None:
    assert _parse_query('{"query": "how do systems work"}') == "how do systems work"


def test_parse_query_fenced_json() -> None:
    content = '```json\n{"query": "test query"}\n```'
    assert _parse_query(content) == "test query"


def test_parse_query_embedded_in_prose() -> None:
    content = 'Here is the query: {"query": "embedded query"} hope that helps.'
    assert _parse_query(content) == "embedded query"


def test_parse_query_garbage_returns_empty() -> None:
    assert _parse_query("I cannot help with that.") == ""


def test_parse_query_empty_query_returns_empty() -> None:
    assert _parse_query('{"query": ""}') == ""


def test_strip_fences_no_fences() -> None:
    assert _strip_fences("plain text") == "plain text"


def test_strip_fences_with_language_tag() -> None:
    assert _strip_fences("```json\n{}\n```") == "{}"
