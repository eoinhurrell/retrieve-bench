"""BM25 retriever: the cheapest baseline, wrapping the ``bm25s`` library.

Every other retriever (dense, ColBERT) must beat this. It is intentionally
minimal — no persistence, no configurable scoring variant — because the
``Retriever`` protocol is the contract downstream code depends on, not this
class's constructor surface.
"""

from __future__ import annotations

from collections.abc import Mapping

import bm25s

from retrieve_bench.retrievers.base import Hit


class BM25Retriever:
    """A lexical BM25 retriever over a fixed ``{doc_id: text}`` corpus.

    The corpus is indexed once at construction; ``search`` is read-only and
    cheap. ``doc_id``\\ s are caller-controlled — they flow straight through
    from the ``corpus`` mapping to the returned :class:`Hit` objects, so this
    class makes no assumption about their meaning.

    .. note::

       This class is structurally typed against ``Mapping[str, str]`` rather
       than ``retrieve_bench.data.Corpus`` (RB-004) so it can be built and
       verified in isolation. RB-004's ``Corpus`` (a dict-backed dataclass)
       is structurally compatible; the coupling tightens at integrate.
    """

    def __init__(self, corpus: Mapping[str, str]) -> None:
        self._doc_ids: list[str] = list(corpus)
        self._bm25 = bm25s.BM25(backend="numpy")
        if self._doc_ids:
            self._bm25.index(bm25s.tokenize(list(corpus.values()), return_ids=True))

    def search(self, query: str, k: int) -> list[Hit]:
        """Return up to ``k`` hits, clamped to the corpus size.

        ``bm25s`` raises if ``k`` exceeds the corpus size, so ``k`` is clamped
        to ``min(k, len(corpus))``. An empty corpus yields an empty list.
        """
        if not self._doc_ids:
            return []
        capped_k = min(k, len(self._doc_ids))
        query_tokens = bm25s.tokenize(query, return_ids=True)
        results, scores = self._bm25.retrieve(query_tokens, k=capped_k)
        indices = results[0].tolist()
        score_values = scores[0].tolist()
        return [
            Hit(doc_id=self._doc_ids[int(idx)], score=float(score))
            for idx, score in zip(indices, score_values, strict=True)
        ]
