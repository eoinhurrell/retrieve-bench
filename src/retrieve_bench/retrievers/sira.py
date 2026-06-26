"""SIRA retriever: LLM-enriched BM25 (the challenger arm).

Implements the SIRA approach ("Superintelligent Retrieval Agent") as described
in the bake-off plan (``docs/sira-vs-dense-notes-bakeoff.md``, Plan C):

- **Index time:** an LLM enriches each document with missing search vocabulary
  (synonyms, layperson terms, alternate names) absent from the doc text.
- **Query time:** the same LLM predicts evidence vocabulary the query omitted.
- **Corpus-statistics filter:** proposed expansion terms are filtered against
  a precomputed document-frequency map (drop absent / overly common / too
  rare terms).
- **Final retrieval:** a single weighted BM25 call combining the original query
  with the validated expansion.

Because :class:`SIRARetriever` implements the ``Retriever`` protocol (it has a
``search(self, query: str, k: int) -> list[Hit]`` method), it flows through
:func:`~retrieve_bench.evaluate.evaluate` and ``compare`` unchanged — no core
edits required.

.. note::

   The BM25 backend is ``bm25s`` (in-process), reusing the same library
   :class:`~retrieve_bench.retrievers.bm25.BM25Retriever` wraps. The query-side
   weighting (alpha) is approximated via token repetition because bm25s's
   ``weight_mask`` parameter weights documents, not query terms. See
   :meth:`SIRARetriever._build_weighted_query`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Mapping
from typing import Protocol, runtime_checkable

import bm25s

from retrieve_bench.datasets._cache import _default_cache_dir
from retrieve_bench.llm import LLMClient
from retrieve_bench.retrievers.base import Hit

logger = logging.getLogger(__name__)


@runtime_checkable
class Expander(Protocol):
    """Minimum interface SIRARetriever needs from an LLM client.

    :class:`~retrieve_bench.llm.LLMClient` satisfies this structurally, as do
    test stubs. Keeps SIRARetriever decoupled from the concrete client.
    """

    def expand(
        self, prompt_template: str, text: str, max_n: int
    ) -> list[str]: ...


#: SIRA document-enrichment prompt (index time). Used verbatim — the bake-off
#: tests the paper's method, not a variant. ``{doc_text}`` and ``{max_n}``
#: are filled by :meth:`LLMClient.expand` at render time.
DOC_ENRICHMENT_PROMPT = """\
You are improving a search index. Given a document, generate NEW search terms \
that are NOT already present in the document text.

Document:
{doc_text}

Your task: identify what vocabulary a user might use to search for this \
document that is MISSING from the document itself — synonyms, abbreviations, \
alternate names, related concepts, or layperson terms for the technical \
concepts above.

Rules:
- Do NOT include any word or phrase (or close variant) already present in the \
document text above.
- Generate at most 10 phrases, 1-{max_n} words each.
- Each phrase must be genuinely new vocabulary, not a rewording of what is \
already there.
- Be DIVERSE: cover as many distinct concepts from the document as possible — \
do not generate multiple synonyms for the same idea.

Think shortly, not more than 10 sentences. Then output only:
{{"keywords": ["...", "..."]}}
"""

#: SIRA query-expansion prompt (query time). Used verbatim.
QUERY_EXPANSION_PROMPT = """\
You are expanding a search query to improve retrieval. Generate NEW terms \
that are NOT already present in the query.

Query:
{doc_text}

Your task: identify vocabulary that a correct answer document would contain \
but that is MISSING from the query — synonyms, domain terms, abbreviations, \
related concepts, or alternate phrasings the answer document would use.

Rules:
- Do NOT include any word or phrase already present in the query text above.
- Generate at most 10 phrases, 1-{max_n} words each.
- Each phrase must add new vocabulary not already in the query.
- Be DIVERSE: cover multiple distinct facets of what a correct answer would \
address — do not generate synonyms for the same concept.

Think shortly, not more than 10 sentences. Then output only:
{{"keywords": ["...", "..."]}}
"""

#: Scale factor for term-repetition weighting (see _build_weighted_query).
_WEIGHT_SCALE = 10


def _hash_inputs(doc_ids: list[str], model_name: str, prompt_hash: str) -> str:
    """Return a short hex hash of the cache-key inputs.

    The hash identifies a unique enriched-corpus build: same corpus + same
    model + same prompt → same hash → reuse the cache. Inputs are sorted for
    determinism.
    """
    payload = json.dumps(
        {"ids": sorted(doc_ids), "model": model_name, "prompt": prompt_hash},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class SIRARetriever:
    """An LLM-enriched BM25 retriever implementing the SIRA approach.

    At construction, each document is enriched with novel search vocabulary
    via an LLM (cached to disk for reuse). At search time, the query is
    expanded with predicted evidence vocabulary, filtered against corpus
    document-frequency statistics, and combined into a single weighted BM25
    query.

    .. note::

       This class is structurally typed against ``Mapping[str, str]`` rather
       than ``retrieve_bench.data.Corpus`` (RB-004), matching the convention in
       :class:`~retrieve_bench.retrievers.bm25.BM25Retriever` and
       :class:`~retrieve_bench.retrievers.dense.DenseRetriever`.

    Parameters
    ----------
    corpus:
        A ``{doc_id: text}`` mapping. The text is the original document; the
        LLM-enriched terms are appended at index time.
    client:
        An :class:`~retrieve_bench.llm.LLMClient` (or any object satisfying the
        :class:`Expander` protocol) for enrichment/expansion. If ``None``, one
        is constructed from ``LMSTUDIO_BASE_URL`` / ``LMSTUDIO_MODEL`` env vars.
    alpha:
        Down-weight for expansion terms relative to the original query
        (default 0.5). Approximated via token repetition in the BM25 query.
    min_df:
        Minimum document frequency for a term to survive the corpus-statistics
        filter (default 2). Terms appearing in fewer than this many docs are
        dropped (too rare to create retrieval margin).
    max_df_frac:
        Maximum document-frequency fraction (default 0.3). Terms appearing in
        more than this fraction of docs are dropped (overly common).
    """

    def __init__(
        self,
        corpus: Mapping[str, str],
        *,
        client: Expander | None = None,
        alpha: float | None = None,
        min_df: int | None = None,
        max_df_frac: float | None = None,
    ) -> None:
        self._doc_ids: list[str] = list(corpus)
        self._client: Expander = client if client is not None else LLMClient()
        self._alpha: float = alpha if alpha is not None else float(
            os.environ.get("SIRA_ALPHA", "0.5")
        )
        self._min_df: int = min_df if min_df is not None else int(
            os.environ.get("SIRA_MIN_DF", "2")
        )
        self._max_df_frac: float = max_df_frac if max_df_frac is not None else float(
            os.environ.get("SIRA_MAX_DF", "0.3")
        )

        if not self._doc_ids:
            self._bm25 = bm25s.BM25(backend="numpy")
            self._df_map: dict[str, int] = {}
            return

        # --- Index-time enrichment (cached) ---
        enriched_texts, enriched_terms_map = self._enrich_corpus(corpus)

        # --- Build BM25 index over enriched docs ---
        self._bm25 = bm25s.BM25(backend="numpy")
        self._bm25.index(
            bm25s.tokenize(enriched_texts, return_ids=True, show_progress=False)
        )

        # --- Compute document-frequency map from the enriched corpus ---
        self._df_map = self._compute_df(enriched_texts)

    def _enrich_corpus(
        self, corpus: Mapping[str, str]
    ) -> tuple[list[str], dict[str, list[str]]]:
        """Enrich each document with LLM-generated terms, using disk cache.

        Returns ``(enriched_texts, enriched_terms_map)`` where
        ``enriched_texts`` is ``original_text + " " + enriched_terms`` per doc,
        and ``enriched_terms_map`` maps ``doc_id -> [terms]``.
        """
        prompt_hash = hashlib.sha256(DOC_ENRICHMENT_PROMPT.encode()).hexdigest()[:16]
        model_name = getattr(self._client, "_model", "")
        cache_key = _hash_inputs(self._doc_ids, model_name, prompt_hash)
        cache_dir = _default_cache_dir() / "sira" / cache_key
        cache_file = cache_dir / "enriched.jsonl"

        enriched_terms_map: dict[str, list[str]] = {}

        if cache_file.exists():
            logger.info("SIRA cache hit: loading enriched corpus from %s", cache_file)
            with cache_file.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        record = json.loads(line)
                        enriched_terms_map[record["doc_id"]] = record["terms"]
        else:
            logger.info("SIRA cache miss: enriching %d docs via LLM", len(self._doc_ids))
            for doc_id in self._doc_ids:
                terms = self._client.expand(
                    DOC_ENRICHMENT_PROMPT, corpus[doc_id], max_n=10
                )
                enriched_terms_map[doc_id] = terms

            # Persist atomically.
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_dir / ".enriched.jsonl.tmp"
            with tmp.open("w", encoding="utf-8") as fh:
                for doc_id in self._doc_ids:
                    record = {
                        "doc_id": doc_id,
                        "terms": enriched_terms_map[doc_id],
                    }
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            os.replace(tmp, cache_file)

        # Build enriched texts: original + terms.
        enriched_texts: list[str] = []
        for doc_id in self._doc_ids:
            original = corpus[doc_id]
            terms = enriched_terms_map.get(doc_id, [])
            enriched = original
            if terms:
                enriched = original + " " + " ".join(terms)
            enriched_texts.append(enriched)

        return enriched_texts, enriched_terms_map

    @staticmethod
    def _compute_df(texts: list[str]) -> dict[str, int]:
        """Compute a token → document-frequency map from *texts*.

        Tokenises each text with the same bm25s tokeniser used for indexing
        (lowercasing + stopword removal + word-boundary splitting) and counts
        how many documents contain each unique token.
        """
        df_map: dict[str, int] = {}
        for text in texts:
            tokens = bm25s.tokenize(
                [text], return_ids=False, show_progress=False
            )[0]
            for token in set(tokens):
                df_map[token] = df_map.get(token, 0) + 1
        return df_map

    def _filter_expansion(self, terms: list[str], n_docs: int) -> list[str]:
        """Filter expansion terms against the corpus document-frequency map.

        A term survives iff every token in it has
        ``min_df <= df(token) <= max_df_frac * n_docs``. Terms absent from the
        index (df=0) are dropped; terms that are too common are also dropped.
        Multi-word phrases are kept only if all their tokens pass.
        """
        max_df = self._max_df_frac * n_docs
        kept: list[str] = []
        for term in terms:
            tokens = bm25s.tokenize(
                [term], return_ids=False, show_progress=False
            )[0]
            if not tokens:
                continue
            passes = all(
                self._min_df <= self._df_map.get(tok, 0) <= max_df
                for tok in tokens
            )
            if passes:
                kept.append(term)
        return kept

    def _build_weighted_query(
        self, original_query: str, expansion_terms: list[str]
    ) -> str:
        """Build a weighted BM25 query string from original + expansion terms.

        bm25s's ``weight_mask`` parameter weights documents (not query terms),
        so alpha-weighting is approximated via token repetition: the original
        query is repeated ``_WEIGHT_SCALE`` times and expansion terms
        ``round(alpha * _WEIGHT_SCALE)`` times, giving a ratio ≈ 1:alpha.
        """
        if not expansion_terms:
            return original_query

        orig_reps = _WEIGHT_SCALE
        exp_reps = max(1, round(self._alpha * _WEIGHT_SCALE))

        parts: list[str] = [original_query] * orig_reps
        expansion_str = " ".join(expansion_terms)
        parts.extend([expansion_str] * exp_reps)
        return " ".join(parts)

    def search(self, query: str, k: int) -> list[Hit]:
        """Return up to ``k`` hits ranked by weighted BM25 score.

        The query is expanded via the LLM, filtered against corpus statistics,
        combined with the original query at weight ``alpha``, and scored with
        BM25 over the enriched corpus. An empty corpus yields an empty list.
        """
        if not self._doc_ids:
            return []

        # --- Query-time expansion ---
        expansion = self._client.expand(
            QUERY_EXPANSION_PROMPT, query, max_n=10
        )

        # --- Corpus-statistics filter ---
        n_docs = len(self._doc_ids)
        filtered = self._filter_expansion(expansion, n_docs)

        # --- Weighted BM25 retrieval ---
        weighted_query = self._build_weighted_query(query, filtered)

        capped_k = min(k, len(self._doc_ids))
        query_tokens = bm25s.tokenize(
            weighted_query, return_ids=True, show_progress=False
        )
        results, scores = self._bm25.retrieve(
            query_tokens, k=capped_k, show_progress=False
        )
        indices = results[0].tolist()
        score_values = scores[0].tolist()
        return [
            Hit(doc_id=self._doc_ids[int(idx)], score=float(score))
            for idx, score in zip(indices, score_values, strict=True)
        ]
