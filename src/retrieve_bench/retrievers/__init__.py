"""Retriever subpackage: protocol, ``Hit``, and concrete retrievers."""

from __future__ import annotations

from retrieve_bench.retrievers.base import Hit, Retriever
from retrieve_bench.retrievers.bm25 import BM25Retriever

__all__ = ["BM25Retriever", "Hit", "Retriever"]
