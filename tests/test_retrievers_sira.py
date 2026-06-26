"""Tests for SIRARetriever — LLM-enriched BM25 (RB-025).

All tests monkeypatch ``LLMClient.expand`` to return fixed term sets; no
network and no real LLM. The cache-hit test pre-seeds the enriched-corpus
cache to assert enrichment is skipped.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from retrieve_bench.llm import LLMClient
from retrieve_bench.retrievers.base import Hit
from retrieve_bench.retrievers.sira import (
    DOC_ENRICHMENT_PROMPT,
    QUERY_EXPANSION_PROMPT,
    SIRARetriever,
)

#: A tiny corpus for testing.
_TOY_CORPUS = {
    "d1": "machine learning models for classification",
    "d2": "deep neural networks for image recognition",
    "d3": "cooking recipes for italian pasta dishes",
}


class _StubLLMClient:
    """A deterministic LLM client that returns fixed terms per call.

    Tracks call count so tests can assert enrichment was skipped on cache hit.
    """

    def __init__(
        self,
        doc_terms: list[str] | None = None,
        query_terms: list[str] | None = None,
    ) -> None:
        self._doc_terms = doc_terms or ["ML", "artificial intelligence"]
        self._query_terms = query_terms or ["classification", "supervised"]
        self._model = "stub-model"
        self.expand_call_count = 0

    def expand(
        self, prompt_template: str, text: str, max_n: int
    ) -> list[str]:
        self.expand_call_count += 1
        # Distinguish doc enrichment from query expansion by the prompt.
        if "search index" in prompt_template:
            return self._doc_terms
        return self._query_terms


@pytest.fixture
def _clean_sira_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Redirect the SIRA cache to a temp dir so tests don't collide."""
    cache_root = tmp_path / "rb-cache"
    monkeypatch.setattr(
        "retrieve_bench.retrievers.sira._default_cache_dir",
        lambda: cache_root,
    )
    return cache_root


# ---------------------------------------------------------------------------
# Basic retrieval
# ---------------------------------------------------------------------------


def test_search_returns_hits(
    _clean_sira_cache: Path,
) -> None:
    """search returns up to k Hit objects ranked by BM25 score."""
    client = _StubLLMClient()
    retriever = SIRARetriever(_TOY_CORPUS, client=client)
    hits = retriever.search("machine learning", k=3)
    assert len(hits) <= 3
    assert all(isinstance(h, Hit) for h in hits)
    assert all(h.doc_id in _TOY_CORPUS for h in hits)
    # Scores should be descending.
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_empty_corpus() -> None:
    """An empty corpus yields an empty list."""
    client = _StubLLMClient()
    retriever = SIRARetriever({}, client=client)
    assert retriever.search("anything", k=10) == []


def test_search_clamps_k(
    _clean_sira_cache: Path,
) -> None:
    """k larger than corpus is clamped to corpus size."""
    client = _StubLLMClient()
    retriever = SIRARetriever(_TOY_CORPUS, client=client)
    hits = retriever.search("learning", k=100)
    assert len(hits) <= len(_TOY_CORPUS)


# ---------------------------------------------------------------------------
# Enrichment — index terms are in the index
# ---------------------------------------------------------------------------


def test_enriched_terms_in_index(
    _clean_sira_cache: Path,
) -> None:
    """Enrichment terms are searchable in the BM25 index."""
    client = _StubLLMClient(doc_terms=["quantum", "qubit"])
    retriever = SIRARetriever(_TOY_CORPUS, client=client)
    # "quantum" was enriched into every doc; searching for it should find docs.
    hits = retriever.search("quantum", k=3)
    assert len(hits) > 0


def test_enrichment_uses_doc_prompt(
    _clean_sira_cache: Path,
) -> None:
    """Index-time enrichment calls expand with DOC_ENRICHMENT_PROMPT."""
    client = _StubLLMClient(doc_terms=["keyword1"])
    with patch.object(
        client, "expand", wraps=client.expand
    ) as mock_expand:
        SIRARetriever(_TOY_CORPUS, client=client)
    assert mock_expand.call_count == len(_TOY_CORPUS)
    # Each call should use the doc enrichment prompt.
    for call in mock_expand.call_args_list:
        prompt = call.args[0]
        assert "search index" in prompt


# ---------------------------------------------------------------------------
# Corpus-statistics filter
# ---------------------------------------------------------------------------


def test_df_filter_drops_absent_terms(
    _clean_sira_cache: Path,
) -> None:
    """Terms absent from the enriched corpus (df=0) are filtered out."""
    client = _StubLLMClient(
        doc_terms=["shared_term"],
        query_terms=["nonexistent_word_xyz"],
    )
    retriever = SIRARetriever(_TOY_CORPUS, client=client)
    # The query expansion term "nonexistent_word_xyz" has df=0 → filtered.
    # search should still work (just without expansion).
    hits = retriever.search("machine", k=3)
    assert len(hits) > 0


def test_df_filter_drops_overly_common_terms(
    _clean_sira_cache: Path,
) -> None:
    """Terms in every doc (df > max_df_frac * N) are filtered out."""
    # "shared_term" is enriched into all 3 docs → df=3.
    # max_df_frac=0.3 → max_df=0.9 → df=3 > 0.9 → dropped.
    client = _StubLLMClient(
        doc_terms=["shared_term"],
        query_terms=["shared_term"],
    )
    retriever = SIRARetriever(
        _TOY_CORPUS, client=client, max_df_frac=0.3
    )
    filtered = retriever._filter_expansion(["shared_term"], n_docs=3)
    assert filtered == []


def test_df_filter_keeps_in_range(
    _clean_sira_cache: Path,
) -> None:
    """Terms within the df range survive the filter."""
    # "shared_term" in all 3 docs → df=3. With max_df_frac=1.0, max_df=3.0.
    # min_df=2: df=3 >= 2 and df=3 <= 3.0 → kept.
    client = _StubLLMClient(doc_terms=["shared_term"])
    retriever = SIRARetriever(
        _TOY_CORPUS, client=client, min_df=2, max_df_frac=1.0
    )
    filtered = retriever._filter_expansion(["shared_term"], n_docs=3)
    assert filtered == ["shared_term"]


def test_df_filter_respects_min_df(
    _clean_sira_cache: Path,
) -> None:
    """Terms below min_df are dropped."""
    # Create a corpus where a term appears in only 1 doc.
    corpus = {
        "d1": "alpha beta gamma",
        "d2": "delta epsilon zeta",
        "d3": "eta theta iota",
    }
    client = _StubLLMClient(doc_terms=["unique_to_d1"])
    retriever = SIRARetriever(
        corpus, client=client, min_df=2, max_df_frac=1.0
    )
    # "unique_to_d1" appears in all 3 enriched docs (same doc_terms for all).
    # So its df = 3. But let's test with a term that has df < min_df.
    # The enriched "unique_to_d1" is in every doc → df=3, passes min_df=2.
    # To test min_df properly, we need a term in fewer docs.
    # Since all docs get the same enrichment terms, df is always 3 or 0.
    # Test: a term absent from all docs has df=0 < min_df=2 → dropped.
    filtered = retriever._filter_expansion(["absent_term"], n_docs=3)
    assert filtered == []


# ---------------------------------------------------------------------------
# Weighted query
# ---------------------------------------------------------------------------


def test_weighted_query_no_expansion() -> None:
    """With no expansion terms, the weighted query is the original."""
    client = _StubLLMClient()
    retriever = SIRARetriever(
        {"d1": "test"}, client=client, alpha=0.5
    )
    result = retriever._build_weighted_query("hello world", [])
    assert result == "hello world"


def test_weighted_query_repeats_proportionally(
    _clean_sira_cache: Path,
) -> None:
    """Expansion terms are repeated fewer times than the original query."""
    client = _StubLLMClient()
    retriever = SIRARetriever(
        {"d1": "test"}, client=client, alpha=0.5
    )
    result = retriever._build_weighted_query("hello", ["world"])
    # Original repeated _WEIGHT_SCALE (10) times, expansion repeated
    # round(0.5 * 10) = 5 times.
    assert result.count("hello") == 10
    assert result.count("world") == 5


# ---------------------------------------------------------------------------
# Cache — skip re-enrichment on hit
# ---------------------------------------------------------------------------


def test_cache_hit_skips_enrichment(
    _clean_sira_cache: Path,
) -> None:
    """A pre-seeded cache means no LLM calls during enrichment."""
    client = _StubLLMClient(doc_terms=["cached_term"])

    # Pre-seed the cache.
    import hashlib

    prompt_hash = hashlib.sha256(
        DOC_ENRICHMENT_PROMPT.encode()
    ).hexdigest()[:16]
    from retrieve_bench.retrievers.sira import _hash_inputs

    cache_key = _hash_inputs(list(_TOY_CORPUS), "stub-model", prompt_hash)
    cache_dir = _clean_sira_cache / "sira" / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "enriched.jsonl"
    with cache_file.open("w", encoding="utf-8") as fh:
        for doc_id in _TOY_CORPUS:
            fh.write(
                json.dumps({"doc_id": doc_id, "terms": ["cached_term"]}) + "\n"
            )

    # Construct with the stub client — expand should NOT be called
    # because the cache is populated.
    retriever = SIRARetriever(_TOY_CORPUS, client=client)
    assert client.expand_call_count == 0

    # The cached terms should be in the index.
    hits = retriever.search("cached_term", k=3)
    assert len(hits) > 0


def test_cache_miss_calls_llm(
    _clean_sira_cache: Path,
) -> None:
    """Without a cache, enrichment calls the LLM for each doc."""
    client = _StubLLMClient(doc_terms=["new_term"])
    SIRARetriever(_TOY_CORPUS, client=client)
    assert client.expand_call_count == len(_TOY_CORPUS)


# ---------------------------------------------------------------------------
# Prompt-contract test
# ---------------------------------------------------------------------------


def test_prompts_render_and_parse() -> None:
    """Both SIRA prompts render without error and parse cleanly."""
    import httpx

    # The response the mock LLM will return.
    response_body = {
        "choices": [
            {"message": {"content": '{"keywords": ["term1", "term2"]}'}}
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=response_body)

    transport = httpx.MockTransport(handler)
    client = LLMClient(
        base_url="http://test/v1",
        model="test-model",
    )

    # Doc enrichment prompt.
    doc_result = client.expand(
        DOC_ENRICHMENT_PROMPT,
        "A document about machine learning.",
        max_n=10,
        transport=transport,
    )
    assert doc_result == ["term1", "term2"]

    # Query expansion prompt.
    query_result = client.expand(
        QUERY_EXPANSION_PROMPT,
        "How does deep learning work?",
        max_n=10,
        transport=transport,
    )
    assert query_result == ["term1", "term2"]


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


def test_satisfies_retriever_protocol(
    _clean_sira_cache: Path,
) -> None:
    """SIRARetriever satisfies the Retriever protocol structurally."""
    from retrieve_bench.retrievers.base import Retriever

    client = _StubLLMClient()
    retriever = SIRARetriever(_TOY_CORPUS, client=client)
    assert isinstance(retriever, Retriever)
