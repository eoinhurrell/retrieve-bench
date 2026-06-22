"""Dense retriever: embedding-based semantic search via sentence-transformers.

Where :mod:`retrieve_bench.retrievers.bm25` matches on lexical overlap, the
dense retriever matches on *meaning* — it resolves synonymy and paraphrase
that BM25 cannot bridge. The first model Splice dogfoods is ``all-MiniLM-L6-v2``
(sentence-transformers): small, fast, and good enough for the v0.1 baseline.

The corpus is embedded once at construction; ``search`` embeds the query and
ranks by cosine similarity (computed as dot product, since embeddings are
L2-normalised).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from sentence_transformers import SentenceTransformer

from retrieve_bench.retrievers.base import Hit


class DenseRetriever:
    """A dense (embedding) retriever over a fixed ``{doc_id: text}`` corpus.

    .. note::

       This class is structurally typed against ``Mapping[str, str]`` rather
       than ``retrieve_bench.data.Corpus`` (RB-004) so it can be built and
       verified in isolation, matching the convention in
       :class:`retrieve_bench.retrievers.bm25.BM25Retriever`. RB-004's
       ``Corpus`` (a dict-backed dataclass) is structurally compatible.
    """

    def __init__(
        self,
        corpus: Mapping[str, str],
        model_name: str = "all-MiniLM-L6-v2",
        cache_folder: str | None = None,
    ) -> None:
        self._doc_ids: list[str] = list(corpus)
        self._model: SentenceTransformer = SentenceTransformer(
            model_name, cache_folder=cache_folder
        )
        if self._doc_ids:
            self._doc_embeddings: np.ndarray = self._model.encode(
                list(corpus.values()),
                convert_to_numpy=True,
                convert_to_tensor=False,
                normalize_embeddings=True,
            )
        else:
            self._doc_embeddings = np.empty((0, 1))

    def search(self, query: str, k: int) -> list[Hit]:
        """Return up to ``k`` hits ranked by descending cosine similarity.

        ``k`` is clamped to the corpus size; an empty corpus yields an empty
        list.
        """
        if not self._doc_ids:
            return []
        query_emb: np.ndarray = self._model.encode(
            [query],
            convert_to_numpy=True,
            convert_to_tensor=False,
            normalize_embeddings=True,
        )
        # Both embeddings are L2-normalised, so dot product = cosine similarity.
        scores: np.ndarray = (self._doc_embeddings @ query_emb.T).flatten()
        capped_k = min(k, len(self._doc_ids))
        # argsort ascending → reverse for descending; take top-k.
        top_indices = np.argsort(scores)[::-1][:capped_k]
        return [
            Hit(doc_id=self._doc_ids[int(idx)], score=float(scores[int(idx)]))
            for idx in top_indices
        ]
