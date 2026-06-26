"""Shared LLM client over an OpenAI-compatible chat-completions endpoint.

Both qrels generation (RB-022) and SIRA's index/query expansion (RB-025) call
an LLM via LM Studio's OpenAI-compatible ``/chat/completions`` endpoint. This
module is the single shared extraction — neither downstream ticket reimplements
HTTP or JSON parsing.

The client is deliberately thin: raw ``httpx`` (no SDK), one method
(:meth:`LLMClient.expand`), and a defensive JSON-parse pipeline that never
raises mid-batch. LM Studio occasionally wraps JSON output in prose or adds
markdown fences; a 510-call qrels generation run must not die at call 400
because the model wrapped one response in backticks.

Constructor configuration follows 12-factor: ``base_url`` and ``model`` default
from ``LMSTUDIO_BASE_URL`` / ``LMSTUDIO_MODEL`` environment variables, with
constructor args overriding for tests.
"""

from __future__ import annotations

import json
import logging
import os
import re

import httpx

logger = logging.getLogger(__name__)

#: Default LM Studio endpoint.
_DEFAULT_BASE_URL = "http://localhost:1234/v1"

#: Default request timeout in seconds.
_DEFAULT_TIMEOUT = 30.0

#: Regex to extract a ``{"keywords": [...]}`` blob from a noisy response.
#:
#: Matches the literal key ``"keywords"`` followed by a JSON array, tolerating
#: arbitrary whitespace. Non-greedy on the array contents so it stops at the
#: first closing bracket. This is the fallback after direct ``json.loads``
#: fails — it catches the case where the model wraps the JSON object inside
#: prose or fences.
_KEYWORDS_RE = re.compile(
    r'\{\s*"keywords"\s*:\s*\[(.*?)\]\s*\}',
    re.DOTALL,
)

#: Regex to extract a ``{"query": "..."}`` blob from a noisy response.
_QUERY_RE = re.compile(
    r'\{\s*"query"\s*:\s*"(.*?)"\s*\}',
    re.DOTALL,
)


def _strip_fences(text: str) -> str:
    """Strip markdown code fences (`` ```json ... ``` ``) from *text*.

    LM Studio models sometimes wrap JSON output in fences. This removes a
    single leading/trailing fence pair, trimming surrounding whitespace.
    Non-fenced text is returned unchanged.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        # Drop the opening fence and an optional language tag (```json).
        lines = stripped.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def _parse_keywords(content: str) -> list[str]:
    """Parse a ``{"keywords": [...]}`` JSON payload from *content*.

    Defensive pipeline (never raises):

    1. Strip markdown code fences.
    2. Attempt ``json.loads`` on the full string.
    3. On failure, regex-extract the first ``{"keywords": [...]}`` blob
       and ``json.loads`` that.
    4. On failure, return ``[]``.

    Returns the keyword list (strings). A payload where ``"keywords"`` is
    absent or not a list yields ``[]``, not an exception.
    """
    cleaned = _strip_fences(content)

    # Attempt 1: direct parse of the full cleaned string.
    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            keywords = payload.get("keywords")
            if isinstance(keywords, list):
                return [str(k) for k in keywords]
    except (json.JSONDecodeError, ValueError):
        pass

    # Attempt 2: regex-extract the first {"keywords": [...]} blob.
    match = _KEYWORDS_RE.search(cleaned)
    if match:
        blob = match.group(0)
        try:
            payload = json.loads(blob)
            if isinstance(payload, dict):
                keywords = payload.get("keywords")
                if isinstance(keywords, list):
                    return [str(k) for k in keywords]
        except (json.JSONDecodeError, ValueError):
            pass

    return []


class LLMClient:
    """A thin client over an OpenAI-compatible ``/chat/completions`` endpoint.

    Configured via constructor args or environment variables:

    - ``base_url`` — endpoint root (default ``LMSTUDIO_BASE_URL`` env or
      ``http://localhost:1234/v1``).
    - ``model`` — model identifier passed in the request body (default
      ``LMSTUDIO_MODEL`` env or empty string).
    - ``timeout`` — per-request timeout in seconds (default 30).

    Constructor args take precedence over environment variables, which take
    precedence over the hard-coded defaults.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
    ) -> None:
        self._base_url = base_url or os.environ.get(
            "LMSTUDIO_BASE_URL", _DEFAULT_BASE_URL
        )
        self._model = model or os.environ.get("LMSTUDIO_MODEL", "")
        self._timeout = timeout

    def expand(
        self,
        prompt_template: str,
        text: str,
        max_n: int,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> list[str]:
        """Render *prompt_template* with *text*/*max_n*, call the LLM, parse keywords.

        ``prompt_template`` must contain ``{doc_text}`` and ``{max_n}`` format
        placeholders (the two SIRA/qrels prompt templates use both). The
        rendered prompt is sent as the user message to ``/chat/completions``;
        the assistant's response is parsed for a ``{"keywords": [...]}`` JSON
        payload via :func:`_parse_keywords`.

        Parameters
        ----------
        prompt_template:
            Prompt text with ``{doc_text}`` and ``{max_n}`` placeholders.
        text:
            The document or query text to interpolate into ``{doc_text}``.
        max_n:
            Maximum number of terms to request (interpolated into ``{max_n}``).
        transport:
            Optional ``httpx.BaseTransport`` for dependency injection in tests
            (e.g. ``httpx.MockTransport``). Production callers leave this as
            ``None`` for the default HTTP transport.

        Returns
        -------
        list[str]
            The parsed keyword list. Returns ``[]`` if the response is
            malformed — **never raises** on a bad response.
        """
        rendered = prompt_template.format(doc_text=text, max_n=max_n)

        request_body: dict[str, object] = {
            "model": self._model,
            "messages": [{"role": "user", "content": rendered}],
            "temperature": 0,
        }

        if transport is not None:
            with httpx.Client(timeout=self._timeout, transport=transport) as client:
                response = client.post(
                    f"{self._base_url}/chat/completions",
                    json=request_body,
                )
        else:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(
                    f"{self._base_url}/chat/completions",
                    json=request_body,
                )

        response.raise_for_status()
        data = response.json()

        content = _extract_assistant_content(data)
        if content is None:
            logger.warning("LLM response missing assistant content: %s", data)
            return []

        keywords = _parse_keywords(content)
        if not keywords:
            logger.warning(
                "Failed to parse keywords from LLM response (returning []): %s",
                content[:200],
            )
        return keywords

    def generate_query(
        self,
        prompt_template: str,
        text: str,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> str:
        """Render *prompt_template* with *text*, call the LLM, parse a single query.

        Sibling to :meth:`expand` for the qrels-generation use case (RB-022):
        the prompt asks the model to emit a single natural-language query as
        ``{{"query": "..."}}`` rather than a keyword list. The rendered prompt
        is sent as the user message; the assistant's response is parsed for the
        query string via :func:`_parse_query`.

        Parameters
        ----------
        prompt_template:
            Prompt text with a ``{doc_text}`` format placeholder.
        text:
            The document or query text to interpolate into ``{doc_text}``.
        transport:
            Optional ``httpx.BaseTransport`` for dependency injection in tests.
            Production callers leave this as ``None``.

        Returns
        -------
        str
            The parsed query string. Returns ``""`` if the response is
            malformed — **never raises** on a bad response.
        """
        rendered = prompt_template.format(doc_text=text)

        request_body: dict[str, object] = {
            "model": self._model,
            "messages": [{"role": "user", "content": rendered}],
            "temperature": 0,
        }

        if transport is not None:
            with httpx.Client(timeout=self._timeout, transport=transport) as client:
                response = client.post(
                    f"{self._base_url}/chat/completions",
                    json=request_body,
                )
        else:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(
                    f"{self._base_url}/chat/completions",
                    json=request_body,
                )

        response.raise_for_status()
        data = response.json()

        content = _extract_assistant_content(data)
        if content is None:
            logger.warning("LLM response missing assistant content: %s", data)
            return ""

        query = _parse_query(content)
        if not query:
            logger.warning(
                "Failed to parse query from LLM response (returning ''): %s",
                content[:200],
            )
        return query


def _parse_query(content: str) -> str:
    """Parse a ``{"query": "..."}`` JSON payload from *content*.

    Defensive pipeline (never raises): strip fences → ``json.loads`` → regex
    extract → return ``""``. A payload where ``"query"`` is absent, not a
    string, or empty yields ``""``.
    """
    cleaned = _strip_fences(content)

    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            query = payload.get("query")
            if isinstance(query, str) and query.strip():
                return query.strip()
    except (json.JSONDecodeError, ValueError):
        pass

    match = _QUERY_RE.search(cleaned)
    if match:
        query = match.group(1)
        query = query.replace('\\"', '"').replace("\\\\", "\\")
        if query.strip():
            return query.strip()

    return ""


def _extract_assistant_content(data: object) -> str | None:
    """Extract the assistant message content from a chat-completions response.

    Handles the standard OpenAI response shape:
    ``{"choices": [{"message": {"content": "..."}}]}``. Returns ``None`` if the
    structure is absent or malformed.
    """
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = first.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if not isinstance(content, str):
        return None
    return content
