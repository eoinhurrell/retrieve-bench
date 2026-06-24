# retrieve-bench

[![CI](https://github.com/eoinhurrell/retrieve-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/eoinhurrell/retrieve-bench/actions/workflows/ci.yml)

An opinionated, vendor-neutral toolkit for evaluating retrieval systems — where hybrid is the default, every number ships with a confidence interval, and lexical baselines are not obsolete.

## Who it's for

You're benchmarking retrieval (BM25, dense embeddings, ColBERT, hybrid) and you want reproducible scores with honest error bars — not a leaderboard number stripped of context. retrieve-bench gives you the IR metrics (nDCG, MRR, Recall), bootstrapped 95% CIs, and a comparison table you can screenshot, all from a Python library or a one-line CLI.

## Quickstart

```bash
uv add retrieve-bench          # or: pip install retrieve-bench
```

```bash
retrieve-bench compare --dataset scifact --retrievers bm25,dense,hybrid
```

That loads SciFact, evaluates all three retrievers with bootstrapped CIs, and prints the comparison table. First run downloads SciFact (~5 MB, cached).

## The 15-line example

This runs end-to-end — copy, paste, execute:

```python
from retrieve_bench.data import Queries, Qrels
from retrieve_bench.retrievers import BM25Retriever
from retrieve_bench.retrievers.dense import DenseRetriever
from retrieve_bench.pipeline import Pipeline
from retrieve_bench.evaluate import evaluate

docs = {"d1": "BM25 is a ranking function used in search engines",
        "d2": "Dense retrieval uses neural embeddings for semantic search"}
queries, qrels = Queries({"q1": "how does bm25 work"}), Qrels({"q1": {"d1": 1}})

bm25, dense = BM25Retriever(docs), DenseRetriever(docs)
hybrid = Pipeline([bm25, dense])  # RRF fusion

for name, r in [("BM25", bm25), ("Dense", dense), ("Hybrid", hybrid)]:
    print(name, evaluate(r, queries, qrels, ["RR", "nDCG@10"]))
```

## Five opinions

1. **Hybrid is the default, not the option.** A `Pipeline` that fuses BM25 + Dense via Reciprocal Rank Fusion is a first-class retriever — it implements the same `Retriever` protocol, so `evaluate(pipeline, ...)` works unchanged.
2. **Every number ships with a confidence interval.** `evaluate_with_ci()` bootstraps over queries (not retrieval — retrieval runs once), so every metric is `0.687 ± 0.045`, never a bare point estimate.
3. **Lexical baselines are not obsolete.** On SciFact, cheap BM25 alone (nDCG@10 0.662) out-ranks a dense neural retriever (0.645). Dense wins recall; BM25 wins ranking. Hybrid gets both.
4. **The `Retriever` protocol is the contract.** `search(query, k) -> list[Hit]` — that's it. BM25, Dense, ColBERT, and Pipeline all satisfy it. Your custom retriever does too.
5. **Evaluation should be reproducible, not magical.** Fixed seeds, cached datasets, checked-in scripts. `uv run scripts/striking_number.py` reproduces the headline number bit-for-bit.

## Results — the striking number

On SciFact (5,183 docs, 300 queries, bootstrap=1000, seed=42):

| Retriever | nDCG@10 | RR | Recall@10 | Recall@100 |
|-----------|---------|-----|-----------|------------|
| BM25 | 0.662 ± 0.048 | 0.636 ± 0.045 | 0.774 ± 0.046 | 0.876 ± 0.035 |
| Dense | 0.645 ± 0.045 | 0.611 ± 0.048 | 0.783 ± 0.048 | 0.925 ± 0.029 |
| **Hybrid (RRF)** | **0.687 ± 0.045** | **0.654 ± 0.045** | **0.822 ± 0.043** | **0.955 ± 0.023** |

Hybrid beats both single retrievers on every metric — and BM25 alone out-ranks Dense on nDCG@10/RR.

![Hybrid vs BM25 vs Dense on SciFact](docs/assets/rb-015-hybrid-striking.png)

Reproduce: `uv run scripts/striking_number.py`
