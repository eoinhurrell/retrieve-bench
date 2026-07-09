"""Limited bake-off smoke test: 3 qrels per style, full corpus retrieval.

Generates queries for only the first 3 notes (per style: keyword/paraphrase/
conceptual), then retrieves over the FULL surviving corpus (~123 notes) with
bm25, dense (MiniLM in-process), and sira. Point estimates only — with n=3
queries per style the bootstrap CIs are meaningless, so this is a pipeline
smoke test, not a publishable result.

Run with LM Studio up and LMSTUDIO_MODEL set:
    LMSTUDIO_MODEL=qwen3-14b-... uv run evaluations/sira_vs_dense_smoke/smoke_bakeoff.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from retrieve_bench.data import Corpus, Qrels, Queries
from retrieve_bench.datasets.notes import load_notes
from retrieve_bench.evaluate import evaluate
from retrieve_bench.llm import LLMClient
from retrieve_bench.qrels import generate_qrels
from retrieve_bench.retrievers.bm25 import BM25Retriever
from retrieve_bench.retrievers.dense import DenseRetriever
from retrieve_bench.retrievers.sira import SIRARetriever

STYLES = ("keyword", "paraphrase", "conceptual")
METRICS = ["MRR", "Recall@5", "Recall@10", "Recall@25", "Recall@50", "Recall@100"]
N_QUERIES = 3
MAX_WORDS = 256

# Repo-relative paths derived from __file__ so the script runs from any cwd
# (evaluations/sira_vs_dense_smoke -> parents[2] == repo root).
REPO_ROOT = Path(__file__).resolve().parents[2]
NOTES_DIR = REPO_ROOT / "data" / "notes"
CACHE_DIR = REPO_ROOT / "data" / "smoke" / "qrels-cache"


def corpus_texts(corpus: Corpus) -> dict[str, str]:
    """Flatten Corpus to {doc_id: 'title text'} for the retriever constructors."""
    out: dict[str, str] = {}
    for did, doc in corpus.docs.items():
        out[did] = f"{doc.title} {doc.text}".strip() if doc.title else doc.text
    return out


def main() -> None:
    model = os.environ.get("LMSTUDIO_MODEL", "(unset)")
    print(f"=== SIRA-vs-dense SMOKE bake-off (n={N_QUERIES}/style) ===")
    print(f"model: {model}")
    print()

    # 1. Load full corpus; slice first N for qrels generation only.
    t0 = time.time()
    corpus = load_notes(NOTES_DIR, max_words=MAX_WORDS)
    print(f"loaded {len(corpus.docs)} notes (max_words={MAX_WORDS}) in {time.time()-t0:.1f}s")
    doc_ids_sorted = sorted(corpus.docs)
    smoke_ids = doc_ids_sorted[:N_QUERIES]
    smoke_corpus = Corpus(docs={i: corpus.docs[i] for i in smoke_ids})
    print(f"qrels generation over first {N_QUERIES}: {smoke_ids}")
    print()

    # 2. Generate 3 qrels per style (isolated cache dir).
    client = LLMClient()
    qrels_by_style: dict[str, tuple[Queries, Qrels]] = {}
    for style in STYLES:
        t1 = time.time()
        res = generate_qrels(
            smoke_corpus, client, style=style, seed=42,
            cache_dir=CACHE_DIR,
        )
        qrels_by_style[style] = (res.queries, res.qrels)
        print(f"  [{style}] {len(res.queries.queries)} queries in {time.time()-t1:.1f}s")
        for qid, q in res.queries.queries.items():
            print(f"      {qid}: {q}")
    print()

    # 3. Print the generated queries for eyeballing.
    print("=== Generated queries ===")
    for style in STYLES:
        qs, _ = qrels_by_style[style]
        print(f"-- {style} --")
        for _qid, q in qs.queries.items():
            print(f"   {q}")
    print()

    # 4. Build retrievers over the FULL corpus. SIRA enriches all docs here.
    texts = corpus_texts(corpus)
    print(f"building retrievers over full corpus ({len(texts)} docs)...")

    print("  bm25...")
    bm25 = BM25Retriever(texts)
    print("  dense (MiniLM-L6-v2)...")
    dense = DenseRetriever(texts)
    t_sira = time.time()
    print("  sira (LLM-enriching full corpus, ~4s/doc, cached on repeat)...")
    sira = SIRARetriever(texts, client=client)
    print(f"  sira built in {time.time()-t_sira:.1f}s")
    print()

    retrievers = [("bm25", bm25), ("dense", dense), ("sira", sira)]

    # 5. Evaluate per style. Point estimates (n=3 — CIs meaningless).
    print("=== Results (point estimates; n=3 queries/style — NOT a real result) ===")
    header = f"{'style':<13} {'retriever':<8} " + " ".join(f"{m:>11}" for m in METRICS)
    print(header)
    print("-" * len(header))
    for style in STYLES:
        qs, qr = qrels_by_style[style]
        for name, retr in retrievers:
            scores = evaluate(retr, qs, qr, METRICS)
            row = f"{style:<13} {name:<8} " + " ".join(f"{scores[m]:>11.3f}" for m in METRICS)
            print(row)
        print()


if __name__ == "__main__":
    main()
