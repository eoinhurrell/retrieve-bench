# Striking number — SciFact hybrid retrieval

## What it measures

BM25 vs Dense (`all-MiniLM-L6-v2`) vs Hybrid (BM25 + Dense fused via Reciprocal
Rank Fusion) on SciFact, scored with **nDCG@10** and a bootstrapped **95%
confidence interval** (1,000 resamples). The headline is the point estimate and
the consistent ordering — not a claimed statistical separation.

## Setup

```bash
uv sync
```

SciFact auto-downloads (~5 MB) to `~/.cache/retrieve-bench/` on first run — no
manual data step.

## Run

```bash
uv run evaluations/striking_number/striking_number.py
```

## Results

On SciFact (5,183 docs, 300 queries, bootstrap=1000, seed=42):

| Pipeline | nDCG@10 | RR | Recall@10 | Recall@100 |
| --- | --- | --- | --- | --- |
| BM25 | 0.662 ± 0.048 | 0.636 ± 0.045 | 0.774 ± 0.046 | 0.876 ± 0.035 |
| Dense | 0.645 ± 0.045 | 0.611 ± 0.048 | 0.783 ± 0.048 | 0.925 ± 0.029 |
| **Hybrid (RRF)** | **0.687 ± 0.045** | **0.654 ± 0.045** | **0.822 ± 0.043** | **0.955 ± 0.023** |

**Hybrid ≈ 0.687 nDCG@10 ± 0.045** — the best of the three, beating BM25 (0.662)
and Dense (0.645) on the canonical ranking metric. The **contrarian beat**:
cheap BM25 alone out-ranks the dense neural retriever on nDCG@10/RR (BM25
0.662 > Dense 0.645; RR 0.636 > 0.611). Dense only wins on recall — it catches
more documents but ranks them worse. Hybrid gets the best of both.

![Hybrid vs BM25 vs Dense on SciFact](./rb-015-hybrid-striking.png)

## Reproducibility

Fixed `seed=42`, `bootstrap=1000`, deterministic tie-breaking by `doc_id`. The
number reproduces bit-for-bit from any working directory — output paths are
derived from `__file__`, so the chart writes next to this script.
