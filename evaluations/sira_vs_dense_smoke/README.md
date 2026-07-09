# SIRA-vs-dense smoke bake-off — notes corpus

## What it measures

SIRA (LLM-enriched BM25) vs Dense (`all-MiniLM-L6-v2`) vs BM25 over a personal
notes/Zettelkasten corpus, across three qrels styles (keyword / paraphrase /
conceptual).

> **POINT ESTIMATES ONLY.** This generates 3 queries per style (n=3) and
> retrieves over the full surviving corpus. With n=3 queries/style the bootstrap
> CIs are **meaningless** — this is a **pipeline smoke test** that exercises the
> SIRA retriever, the qrels generator, and the eval harness end-to-end, **not a
> publishable result**. For the real, stratified ± bake-off at n=123, see the
> results writeup below.

## Setup

- **Notes corpus:** place frontmatter'd markdown notes under the repo-root
  `data/notes/` directory (gitignored — user-supplied). The loader requires a
  frontmatter `id` and applies a `max_words=256` length filter.
- **Qrels cache:** generated qrels land under `data/smoke/qrels-cache/`
  (gitignored runtime cache).
- **LLM:** requires [LM Studio](https://lmstudio.ai/) running with an
  OpenAI-compatible endpoint and `LMSTUDIO_MODEL` set to a loaded model.

## Run

```bash
LMSTUDIO_MODEL=<model> uv run evaluations/sira_vs_dense_smoke/smoke_bakeoff.py
```

## Results

For the full stratified `±` table (n=123 queries/style, the real bake-off), the
cost accounting, and an honest read of the hypotheses, see
[`./sira-vs-dense-results.md`](./sira-vs-dense-results.md).

---

> ⚠️ **Caveat:** this smoke script is a **pipeline smoke test, not a real
> result.** The n=3 point estimates it prints have no statistical meaning; read
> the linked writeup for the publishable numbers.
