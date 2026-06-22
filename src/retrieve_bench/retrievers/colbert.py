"""ColBERT retriever: late-interaction ranking via the ``pylate`` library.

This is the strongest single-stage retriever in retrieve-bench's default
roster — it uses answerai-colbert-small's late-interaction (MaxSim) scoring,
which captures semantic matches that BM25 and single-vector dense models miss.
It is heavier than the alternatives (torch + a 138M-param model) but the
latency is acceptable for benchmark-scale corpora (~10ms/query on CPU).

.. note::

   Like :class:`BM25Retriever`, this class is structurally typed against
   ``Mapping[str, str]`` rather than ``retrieve_bench.data.Corpus`` (RB-004)
   so it can be built and verified in isolation. The coupling tightens at
   integrate.

Spike note
----------

Investigated 2026-06-22 during RB-007. **Outcome: GO** for v0.1.

**Model id correction:** the ticket referenced ``answerai-colbert-small``,
which is not a valid HuggingFace identifier. The canonical model is
``answerdotai/answerai-colbert-small-v1`` (320k downloads, Apache-2.0).

**Latency:** ~9-13ms per query (encode query + MaxSim score) on CPU for a
5-doc toy corpus. Scales with corpus size via the MaxSim matmul but remains
fast at benchmark scale (hundreds-thousands of docs).

**Memory footprint:** ~923MB peak RSS (torch runtime + 138M-param model
weights in float32). Acceptable for a benchmarking tool; heavier than BM25
(negligible) or dense single-vector (~500MB with MiniLM-L6-v2).

**API rough edges (worked around in this wrapper):**

1. ``ColBERT`` is not exported from the ``pylate`` top-level namespace —
   import from ``pylate.models``.
2. The model has no ``.score()`` method — use ``pylate.scores.colbert_scores``
   (the raw MaxSim primitive) instead.
3. ``model.encode()`` returns ``numpy.ndarray`` by default (not tensors);
   pass ``convert_to_numpy=False`` for the torch path that ``colbert_scores``
   requires.
4. ``padding=True`` returns a ``list[Tensor]`` shaped ``(1, padded_len, 96)``
   per document — must ``torch.cat(..., dim=0)`` to rectangularize into
   ``(num_docs, max_tokens, 96)`` before scoring.
5. A harmless ``linear.weight UNEXPECTED`` warning prints on load
   (cross-architecture weight loading; documented by sentence-transformers).

**Future optimisations (out of scope for v0.1):**

- The ``fast-plaid`` / flash MaxSim backend (CUDA-only; ~10x faster but adds
  native deps). The torch backend is fast enough at benchmark scale.
- Persisting the encoded corpus index to disk (re-encode per run for now).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import torch
from pylate.models import ColBERT
from pylate.scores import colbert_scores

from retrieve_bench.retrievers.base import Hit

DEFAULT_MODEL = "answerdotai/answerai-colbert-small-v1"


class ColBERTSmallRetriever:
    """A late-interaction ColBERT retriever over a fixed ``{doc_id: text}`` corpus.

    The corpus is encoded once at construction (padded to the batch's max token
    length and concatenated into a rectangular index tensor). ``search`` encodes
    the query, computes MaxSim scores against every document via
    :func:`pylate.scores.colbert_scores`, and returns the top-``k`` hits.

    Parameters
    ----------
    corpus
        A ``{doc_id: text}`` mapping. ``doc_id`` s are caller-controlled — they
        flow straight through to the returned :class:`Hit` objects.
    model_name
        The HuggingFace identifier of a ColBERT-compatible model. Defaults to
        ``answerdotai/answerai-colbert-small-v1``.
    """

    def __init__(
        self,
        corpus: Mapping[str, str],
        model_name: str = DEFAULT_MODEL,
    ) -> None:
        self._doc_ids: list[str] = list(corpus)
        self._model = ColBERT(model_name_or_path=model_name)
        if self._doc_ids:
            doc_embeddings = cast(
                "list[torch.Tensor]",
                self._model.encode(
                    list(corpus.values()),
                    is_query=False,
                    padding=True,
                    convert_to_numpy=False,
                ),
            )
            # encode(padding=True) returns list[Tensor(1, padded_len, dim)] —
            # one padded tensor per document. Concatenate along the batch axis
            # into a single (num_docs, max_tokens, dim) index tensor.
            self._doc_embeddings = torch.cat(doc_embeddings, dim=0)
        else:
            self._doc_embeddings = torch.empty(0)

    def search(self, query: str, k: int) -> list[Hit]:
        """Return up to ``k`` hits ranked by descending MaxSim score.

        ``k`` is clamped to the corpus size. An empty corpus yields an empty
        list without contacting the model.
        """
        if not self._doc_ids:
            return []
        capped_k = min(k, len(self._doc_ids))
        query_embeddings = cast(
            "list[torch.Tensor]",
            self._model.encode(
                [query],
                is_query=True,
                padding=True,
                convert_to_numpy=False,
            ),
        )
        query_tensor = torch.cat(query_embeddings, dim=0)
        scores = colbert_scores(
            queries_embeddings=query_tensor,
            documents_embeddings=self._doc_embeddings,
        )
        # scores shape: (1, num_docs) — one MaxSim score per document.
        score_values = scores[0].tolist()
        ranked = sorted(
            zip(self._doc_ids, score_values, strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )[:capped_k]
        return [Hit(doc_id=doc_id, score=float(score)) for doc_id, score in ranked]
