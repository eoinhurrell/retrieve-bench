"""Document-driven synthetic qrels generation in three query styles.

The SIRA-vs-dense bake-off (``docs/sira-vs-dense-notes-bakeoff.md`) evaluates
retrievers on a personal Zettelkasten. This module generates the qrels that
evaluation depends on. It is the **gate** of the arc — no retriever can be
scored without generated queries.

The approach is **document-driven**: one query per surviving note, and the
note *is* the known-relevant document (``rel=1`` by construction). This
sidesteps the self-selection bias of endpoint-driven generation (the old
RB-001 draft) and needs no judge — relevance is definitional.

Three query styles probe different retrieval regimes:

* **keyword** — the query reuses the note's own vocabulary. Both lexical and
  dense retrievers should find the note; this is a sanity floor.
* **paraphrase** — the query paraphrases the note using different surface
  forms. Dense's home turf.
* **conceptual** — the query describes the note's *concepts* using **none** of
  the note's vocabulary. This is the discriminative test where SIRA (LLM query
  expansion) and dense make opposite predictions. A post-hoc overlap filter
  drops queries that leak the note's tokens, with bounded regeneration.

A note on output shape: the SIRA prompts in the plan emit
``{"keywords": [...]}`` (expansion terms). This module instead asks the LLM
to emit ``{"query": "..."}`` — a single natural-language query a user might
type. The three templates below are distinct from the SIRA
enrichment/expansion prompts. The ``{"query": "..."}`` parsing lives in
:func:`retrieve_bench.llm._parse_query` (sibling to ``_parse_keywords``),
exposed via :meth:`retrieve_bench.llm.LLMClient.generate_query`.

Resumability: each generated ``(qid, query, doc_id)`` triple is appended to an
on-disk JSONL cache as it is produced, so a crash at note 400 loses nothing.
On restart, the cache is loaded and completed doc_ids are skipped.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from retrieve_bench.data import Corpus, Qrels, Queries
from retrieve_bench.io import _atomic_write_text

logger = logging.getLogger(__name__)

#: Valid query-generation styles, in order of lexical difficulty.
STYLES: tuple[str, ...] = ("keyword", "paraphrase", "conceptual")

#: Default cache directory for resumable generation.
_DEFAULT_CACHE_DIR = Path("data/qrels-cache")

#: Default overlap threshold (Jaccard over lowercase word sets) above which a
#: conceptual query is rejected for leaking the note's vocabulary. 0.3 is
#: deliberately strict — the conceptual test is invalid if the query shares
#: many tokens with the note.
_DEFAULT_MAX_OVERLAP = 0.3

#: Default number of regeneration attempts before giving up on a conceptual
#: query and skipping the doc.
_DEFAULT_MAX_RETRIES = 3


# ---------------------------------------------------------------------------
# Prompt templates (one per style)
# ---------------------------------------------------------------------------

#: Keyword style: reuses the note's own vocabulary.
_KEYWORD_PROMPT = """\
You are writing a search query that a user would type to find the note below.

Note:
{doc_text}

Write a SHORT query (5-15 words) that reuses the note's own keywords and key \
phrases. The query should sound like a direct keyword search.

Output ONLY a JSON object:
{{"query": "your query here"}}
"""

#: Paraphrase style: rephrases the note using different surface forms.
_PARAPHRASE_PROMPT = """\
You are writing a search query that a user would type to find the note below.

Note:
{doc_text}

Write a SHORT query (5-15 words) that paraphrases the note's main idea using \
DIFFERENT words and phrasing than the note itself. Do not copy phrases \
verbatim — restate the concept in your own words.

Output ONLY a JSON object:
{{"query": "your query here"}}
"""

#: Conceptual style: describes the concepts WITHOUT using the note's vocabulary.
_CONCEPTUAL_PROMPT = """\
You are writing a search query that a user would type to find the note below.

Note:
{doc_text}

Write a SHORT query (5-15 words) that asks about the CONCEPTS this note covers \
but does NOT use any word or phrase from the note text above. Use synonyms, \
layperson terms, or alternate names instead. A good searcher who has never \
read this note should still type your query.

Rules:
- Do NOT include any word (or close variant) that appears in the note above.
- Describe the concepts, not the title.

Output ONLY a JSON object:
{{"query": "your query here"}}
"""

#: Style → prompt template mapping.
_PROMPTS: dict[str, str] = {
    "keyword": _KEYWORD_PROMPT,
    "paraphrase": _PARAPHRASE_PROMPT,
    "conceptual": _CONCEPTUAL_PROMPT,
}


# ---------------------------------------------------------------------------
# Query-generation client protocol
# ---------------------------------------------------------------------------


class QueryGenerator(Protocol):
    """A client that generates a single query string from a prompt + note text.

    :class:`retrieve_bench.llm.LLMClient` satisfies this protocol via its
    ``generate_query`` method. Tests pass a canned implementation.
    """

    def generate_query(self, prompt_template: str, text: str) -> str:
        """Render *prompt_template* with the note text and return one query.

        Returns ``""`` if the response is malformed (never raises mid-batch).
        """
        ...


# ---------------------------------------------------------------------------
# Overlap metric
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> set[str]:
    """Lowercase word-token set for overlap comparison.

    Splits on non-alphanumeric boundaries. Short tokens (≤2 chars) are dropped
    to avoid stopword noise dominating the overlap ratio.
    """
    return {tok for tok in re.split(r"\W+", text.lower()) if len(tok) > 2}


def _overlap(query: str, doc_text: str) -> float:
    """Jaccard overlap between the token sets of *query* and *doc_text*.

    Returns ``0.0`` if either set is empty (no overlap to penalise when one
    side is degenerate).
    """
    q_tokens = _tokenize(query)
    d_tokens = _tokenize(doc_text)
    if not q_tokens or not d_tokens:
        return 0.0
    intersection = q_tokens & d_tokens
    union = q_tokens | d_tokens
    return len(intersection) / len(union)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QrelsResult:
    """The generated queries and qrels, plus generation statistics.

    Attributes
    ----------
    queries:
        The generated query set (``qid -> query text``).
    qrels:
        Relevance judgements (``qid -> {doc_id -> 1}``).
    n_generated:
        Number of queries successfully generated.
    n_skipped:
        Number of docs skipped (parse failure or overlap-filter exhaustion).
    """

    queries: Queries
    qrels: Qrels
    n_generated: int
    n_skipped: int


# ---------------------------------------------------------------------------
# Cache (resumability)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CachedTriple:
    """One ``(qid, query, doc_id)`` triple from the resumability cache."""

    qid: str
    query: str
    doc_id: str


def _cache_path(style: str, cache_dir: Path | str) -> Path:
    """Resolve the JSONL cache path for *style* under *cache_dir*."""
    return Path(cache_dir) / f"{style}.jsonl"


def _load_cache(style: str, cache_dir: Path | str) -> dict[str, _CachedTriple]:
    """Load cached triples for *style*, keyed by ``doc_id``.

    Returns an empty dict if the cache file does not exist or is unreadable.
    Malformed lines are skipped + logged (a partial append line from a crash
    is the expected failure mode — the atomic write prevents a corrupt *file*,
    but the last line may be truncated if the process died mid-write).
    """
    path = _cache_path(style, cache_dir)
    if not path.exists():
        return {}

    triples: dict[str, _CachedTriple] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            doc_id = obj["doc_id"]
            triples[doc_id] = _CachedTriple(
                qid=obj["qid"], query=obj["query"], doc_id=doc_id
            )
        except (json.JSONDecodeError, KeyError, TypeError):
            logger.warning("Skipping malformed cache line in %s: %s", path, line[:100])
    return triples


def _append_cache(
    style: str,
    cache_dir: Path | str,
    triple: _CachedTriple,
) -> None:
    """Append *triple* to the style's JSONL cache atomically.

    Uses read-modify-write via :func:`retrieve_bench.io._atomic_write_text`:
    read the current file, append the new line, rewrite atomically. This is
    O(n) per append but n is small (~170 docs) and correctness (no partial
    lines on crash) trumps throughput here. A tmp+rename per append would lose
    the append-on-crash property; the atomic full-file write preserves it.
    """
    path = _cache_path(style, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = ""
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if existing and not existing.endswith("\n"):
            existing += "\n"
    new_line = json.dumps(
        {"qid": triple.qid, "query": triple.query, "doc_id": triple.doc_id},
        ensure_ascii=False,
    )
    _atomic_write_text(path, existing + new_line + "\n")


# ---------------------------------------------------------------------------
# Core generation
# ---------------------------------------------------------------------------


def generate_qrels(
    corpus: Corpus,
    client: QueryGenerator,
    *,
    style: str,
    seed: int = 42,
    cache_dir: Path | str = _DEFAULT_CACHE_DIR,
    max_overlap: float = _DEFAULT_MAX_OVERLAP,
    max_retries: int = _DEFAULT_MAX_RETRIES,
) -> QrelsResult:
    """Generate document-driven qrels for *corpus* in the given *style*.

    For each ``Doc`` in the corpus, render the style-specific prompt, ask
    *client* to generate a query, and record ``qrels[qid][doc_id] = 1``. The
    note is the relevant document by construction.

    **Conceptual style** applies a post-hoc overlap filter: if the generated
    query's token overlap with the note exceeds ``max_overlap`` (Jaccard), it
    is regenerated up to ``max_retries`` times; if still high-overlap, the doc
    is skipped + logged.

    **Resumability:** each generated triple is appended to
    ``{cache_dir}/{style}.jsonl`` as it is produced. On restart, completed
    doc_ids are loaded from the cache and skipped.

    Parameters
    ----------
    corpus:
        The corpus to generate queries for.
    client:
        A :class:`QueryGenerator` — any object with a ``generate_query``
        method (e.g. :class:`~retrieve_bench.llm.LLMClient`). Must never raise
        mid-batch.
    style:
        One of ``"keyword"``, ``"paraphrase"``, ``"conceptual"``.
    seed:
        Recorded for reproducibility (not currently threaded into the client;
        the cache JSONL is the real reproducibility anchor).
    cache_dir:
        Directory for the resumability cache (default ``data/qrels-cache``).
    max_overlap:
        Conceptual-style overlap threshold (default 0.3 Jaccard).
    max_retries:
        Conceptual-style regeneration attempts before skipping (default 3).

    Returns
    -------
    QrelsResult
        The generated ``Queries`` + ``Qrels`` and generation stats.

    Raises
    ------
    ValueError
        If *style* is not one of :data:`STYLES`.
    """
    if style not in STYLES:
        raise ValueError(
            f"Unknown style {style!r}. Valid styles: {', '.join(STYLES)}."
        )

    prompt_template = _PROMPTS[style]
    is_conceptual = style == "conceptual"

    # Load resumability cache; skip already-completed doc_ids.
    cached = _load_cache(style, cache_dir)

    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}
    n_generated = 0
    n_skipped = 0

    for doc_id, doc in corpus.docs.items():
        # Resumability: skip if this doc was already generated in a prior run.
        if doc_id in cached:
            triple = cached[doc_id]
            queries[triple.qid] = triple.query
            qrels[triple.qid] = {doc_id: 1}
            n_generated += 1
            continue

        doc_text = f"{doc.title} {doc.text}".strip() if doc.title else doc.text

        query = _generate_one(
            client=client,
            prompt_template=prompt_template,
            doc_text=doc_text,
        )

        # Conceptual overlap filter with bounded regeneration.
        if is_conceptual and query:
            attempts = 0
            while _overlap(query, doc_text) > max_overlap and attempts < max_retries:
                logger.info(
                    "Conceptual query for %s has high overlap (%.2f > %.2f); "
                    "regenerating (attempt %d/%d)",
                    doc_id,
                    _overlap(query, doc_text),
                    max_overlap,
                    attempts + 1,
                    max_retries,
                )
                query = _generate_one(
                    client=client,
                    prompt_template=prompt_template,
                    doc_text=doc_text,
                )
                attempts += 1

            if _overlap(query, doc_text) > max_overlap:
                logger.warning(
                    "Skipping doc %s: conceptual query overlap %.2f > %.2f "
                    "after %d retries",
                    doc_id,
                    _overlap(query, doc_text),
                    max_overlap,
                    max_retries,
                )
                query = ""

        if not query:
            n_skipped += 1
            continue

        qid = f"q{doc_id}"
        queries[qid] = query
        qrels[qid] = {doc_id: 1}
        n_generated += 1

        # Append to cache for resumability.
        _append_cache(
            style,
            cache_dir,
            _CachedTriple(qid=qid, query=query, doc_id=doc_id),
        )

    logger.info(
        "Generated %d %s queries (%d skipped, seed=%d)",
        n_generated,
        style,
        n_skipped,
        seed,
    )

    return QrelsResult(
        queries=Queries(queries=queries),
        qrels=Qrels(qrels=qrels),
        n_generated=n_generated,
        n_skipped=n_skipped,
    )


def _generate_one(
    client: QueryGenerator,
    prompt_template: str,
    doc_text: str,
) -> str:
    """Generate a single query, returning ``""`` on failure (never raises).

    A thin wrapper around the client so the generation loop stays flat.
    """
    try:
        return client.generate_query(prompt_template, doc_text)
    except Exception:
        logger.exception("Query generation failed; returning empty query")
        return ""
