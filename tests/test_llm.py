"""Tests for the shared LLM client (RB-021).

Covers: defensive JSON parsing (clean, fenced, prose-wrapped, garbage),
env-var defaults, constructor overrides, and the HTTP layer via
``httpx.MockTransport`` — no real network calls.
"""

from __future__ import annotations

import httpx
import pytest

from retrieve_bench.llm import (
    LLMClient,
    _extract_assistant_content,
    _parse_keywords,
    _strip_fences,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

#: A minimal prompt template matching the SIRA/qrels convention.
_PROMPT = (
    "Document:\n{doc_text}\n\nGenerate at most {max_n} terms.\n"
    'Output: {{"keywords": [...]}}'
)


def _make_transport(content: str, status_code: int = 200) -> httpx.MockTransport:
    """Build a MockTransport that always responds with *content* as assistant message."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=status_code,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": content}}
                ]
            },
        )

    return httpx.MockTransport(handler)


# ---------------------------------------------------------------------------
# _strip_fences
# ---------------------------------------------------------------------------


def test_strip_fences_removes_json_fence() -> None:
    assert _strip_fences('```json\n{"keywords": ["a"]}\n```') == '{"keywords": ["a"]}'


def test_strip_fences_removes_plain_fence() -> None:
    assert _strip_fences('```\n{"keywords": ["a"]}\n```') == '{"keywords": ["a"]}'


def test_strip_fences_passthrough_no_fence() -> None:
    assert _strip_fences('{"keywords": ["a"]}') == '{"keywords": ["a"]}'


# ---------------------------------------------------------------------------
# _parse_keywords
# ---------------------------------------------------------------------------


def test_parse_keywords_clean_json() -> None:
    result = _parse_keywords('{"keywords": ["alpha", "beta"]}')
    assert result == ["alpha", "beta"]


def test_parse_keywords_fenced_json() -> None:
    result = _parse_keywords('```json\n{"keywords": ["alpha"]}\n```')
    assert result == ["alpha"]


def test_parse_keywords_json_in_prose() -> None:
    result = _parse_keywords(
        'Here are the terms:\n{"keywords": ["alpha", "beta"]}\nThat is all.'
    )
    assert result == ["alpha", "beta"]


def test_parse_keywords_garbage_returns_empty() -> None:
    assert _parse_keywords("I cannot help with that.") == []


def test_parse_keywords_empty_string() -> None:
    assert _parse_keywords("") == []


def test_parse_keywords_missing_keywords_key() -> None:
    assert _parse_keywords('{"other": ["a"]}') == []


def test_parse_keywords_keywords_not_list() -> None:
    assert _parse_keywords('{"keywords": "not a list"}') == []


# ---------------------------------------------------------------------------
# _extract_assistant_content
# ---------------------------------------------------------------------------


def test_extract_assistant_content_standard() -> None:
    data = {"choices": [{"message": {"role": "assistant", "content": "hello"}}]}
    assert _extract_assistant_content(data) == "hello"


def test_extract_assistant_content_missing_choices() -> None:
    assert _extract_assistant_content({}) is None


def test_extract_assistant_content_empty_choices() -> None:
    assert _extract_assistant_content({"choices": []}) is None


def test_extract_assistant_content_not_dict() -> None:
    assert _extract_assistant_content("not a dict") is None


# ---------------------------------------------------------------------------
# LLMClient.expand — JSON-parse cases via MockTransport
# ---------------------------------------------------------------------------


def test_expand_clean_json() -> None:
    client = LLMClient(base_url="http://test/v1", model="test-model")
    transport = _make_transport('{"keywords": ["term1", "term2"]}')
    result = client.expand(_PROMPT, "some document text", 5, transport=transport)
    assert result == ["term1", "term2"]


def test_expand_fenced_json() -> None:
    client = LLMClient(base_url="http://test/v1", model="test-model")
    transport = _make_transport('```json\n{"keywords": ["term1"]}\n```')
    result = client.expand(_PROMPT, "doc", 3, transport=transport)
    assert result == ["term1"]


def test_expand_json_in_prose() -> None:
    client = LLMClient(base_url="http://test/v1", model="test-model")
    transport = _make_transport(
        'Sure! Here you go:\n{"keywords": ["alpha", "beta"]}\nHope that helps.'
    )
    result = client.expand(_PROMPT, "doc", 10, transport=transport)
    assert result == ["alpha", "beta"]


def test_expand_garbage_returns_empty() -> None:
    client = LLMClient(base_url="http://test/v1", model="test-model")
    transport = _make_transport("I cannot generate keywords for this.")
    result = client.expand(_PROMPT, "doc", 5, transport=transport)
    assert result == []


# ---------------------------------------------------------------------------
# LLMClient — env-var defaults and constructor overrides
# ---------------------------------------------------------------------------


def test_constructor_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LMSTUDIO_BASE_URL", "http://env-host/v1")
    monkeypatch.setenv("LMSTUDIO_MODEL", "env-model")
    client = LLMClient()
    assert client._base_url == "http://env-host/v1"
    assert client._model == "env-model"


def test_constructor_args_override_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LMSTUDIO_BASE_URL", "http://env-host/v1")
    monkeypatch.setenv("LMSTUDIO_MODEL", "env-model")
    client = LLMClient(base_url="http://override/v1", model="override-model")
    assert client._base_url == "http://override/v1"
    assert client._model == "override-model"


def test_constructor_hardcoded_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LMSTUDIO_BASE_URL", raising=False)
    monkeypatch.delenv("LMSTUDIO_MODEL", raising=False)
    client = LLMClient()
    assert client._base_url == "http://localhost:1234/v1"
    assert client._model == ""


# ---------------------------------------------------------------------------
# LLMClient.expand — request shape (verify the POST body via MockTransport)
# ---------------------------------------------------------------------------


def test_expand_sends_correct_request_body() -> None:
    """The POST body must contain the rendered prompt as user message."""
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"keywords": ["x"]}'}}]},
        )

    client = LLMClient(base_url="http://test/v1", model="my-model")
    client.expand(_PROMPT, "hello world", 7, transport=httpx.MockTransport(handler))

    assert len(captured) == 1
    import json

    body = json.loads(captured[0].content)
    assert body["model"] == "my-model"
    expected_content = _PROMPT.format(doc_text="hello world", max_n=7)
    assert body["messages"] == [{"role": "user", "content": expected_content}]
    assert captured[0].url.path == "/v1/chat/completions"


def test_expand_post_to_correct_url() -> None:
    """The request goes to ``<base_url>/chat/completions``."""
    captured: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(str(request.url))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"keywords": []}'}}]}
        )

    client = LLMClient(base_url="http://my-host:9999/v1", model="m")
    client.expand(_PROMPT, "doc", 5, transport=httpx.MockTransport(handler))
    assert captured[0] == "http://my-host:9999/v1/chat/completions"
