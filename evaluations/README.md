# Example evaluations

These are runnable **example evaluations** that use the retrieve-bench library
over real corpora — distinct from the unit tests in [`../tests/`](../tests/),
which verify the library's own code. Each folder here is a self-contained,
reproducible experiment: a script, its README, its results writeup, and its
outputs, all co-located.

| Example | Measures | Corpus | Run command | Folder |
| --- | --- | --- | --- | --- |
| Striking number | BM25 / Dense / Hybrid (RRF) on SciFact, nDCG@10 ± bootstrap 95% CI | SciFact (5,183 docs, 300 queries) | `uv run evaluations/striking_number/striking_number.py` | [`striking_number/`](striking_number/) |
| SIRA-vs-dense smoke | SIRA (LLM-enriched BM25) / Dense / BM25 over a notes corpus, smoke point estimates | Personal notes/Zettelkasten (`data/notes/`) | `LMSTUDIO_MODEL=<model> uv run evaluations/sira_vs_dense_smoke/smoke_bakeoff.py` | [`sira_vs_dense_smoke/`](sira_vs_dense_smoke/) |
| Reranker tax | BM25 vs BM25+cross-encoder reranker on SciFact — nDCG@10 ± CI vs p50/p95 latency, + a recall-ceiling panel | SciFact (5,183 docs, 300 queries) | `uv run jupyter nbconvert --execute --to notebook --inplace evaluations/reranker_tax/reranker_tax.ipynb` | [`reranker_tax/`](reranker_tax/) |

> **Note on `data/`:** the repo-root [`../data/`](../data/) directory is a
> **gitignored runtime cache** — datasets, notes corpora, and qrels/SIRA caches
> land there at run time and are **not** committed. The notes corpus for the
> SIRA smoke bake-off is user-supplied; SciFact downloads automatically on first
> run.

For the library and CLI themselves, see the root
[`../README.md`](../README.md).
