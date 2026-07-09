# retrieve-bench

[![CI](https://github.com/eoinhurrell/retrieve-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/eoinhurrell/retrieve-bench/actions/workflows/ci.yml)

An opinionated, vendor-neutral toolkit for evaluating retrieval systems — where hybrid is the default, every number ships with a confidence interval, and lexical baselines are not obsolete.

## Who it's for

You're benchmarking retrieval (BM25, dense embeddings, ColBERT, hybrid) and you want reproducible scores with honest error bars — not a leaderboard number stripped of context. retrieve-bench gives you the IR metrics (nDCG, MRR, Recall), bootstrapped 95% CIs, and a comparison table you can screenshot, all from a Python library or a CLI with three subcommands.

## Quickstart

```bash
uv add retrieve-bench          # or: pip install retrieve-bench
```

```bash
# Compare BM25, Dense, and Hybrid with bootstrapped CIs on SciFact
retrieve-bench compare --dataset scifact --retrievers bm25,dense,hybrid
```

```bash
# Point estimates for a single retriever
retrieve-bench evaluate --dataset scifact --retriever bm25

# Smoke test: first 10 queries, custom metric set
retrieve-bench evaluate --dataset scifact --retriever hybrid --metrics nDCG@10,RR --limit 10
```

First run downloads SciFact (~5 MB, cached under `$XDG_CACHE_HOME/retrieve-bench`).

## Reusing it elsewhere

retrieve-bench isn't on PyPI — depend on the git repo to use it from another uv
project and benchmark your own retriever:

```bash
uv add "retrieve-bench @ git+https://github.com/eoinhurrell/retrieve-bench.git"
```

See [docs/reusing-retrieve-bench.md](docs/reusing-retrieve-bench.md) for the full
guide: pinning a rev/tag, SSH for private repos, wrapping your retriever in the
`Retriever` protocol, and bringing your own corpus/queries/qrels.

## The 15-line example

Copy, paste, execute — runs end-to-end with no external data:

```python
from retrieve_bench.data import Queries, Qrels
from retrieve_bench.retrievers.bm25 import BM25Retriever
from retrieve_bench.retrievers.dense import DenseRetriever
from retrieve_bench.pipeline import Pipeline
from retrieve_bench.evaluate import evaluate

docs = {"d1": "BM25 is a ranking function used in search engines",
        "d2": "Dense retrieval uses neural embeddings for semantic search"}
queries = Queries({"q1": "how does bm25 work"})
qrels = Qrels({"q1": {"d1": 1}})

bm25 = BM25Retriever(docs)
dense = DenseRetriever(docs)
hybrid = Pipeline([bm25, dense])          # RRF fusion

for name, r in [("BM25", bm25), ("Dense", dense), ("Hybrid", hybrid)]:
    print(name, evaluate(r, queries, qrels, ["RR", "nDCG@10"]))
```

## The `Retriever` protocol

The entire library is built on one contract:

```python
class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Hit]: ...
```

BM25, Dense (MiniLM-L6-v2), ColBERT (answerai-colbert-small-v1), and Pipeline all satisfy it. Your custom retriever does too — implement `search` and every downstream function (`evaluate`, `evaluate_with_ci`, `Pipeline`) works unchanged. `Hit` is a frozen dataclass with `doc_id: str` and `score: float`.

## Bootstrapped confidence intervals

Every metric ships as `value ± half_width` via seeded bootstrap resampling over queries:

```python
from retrieve_bench.bootstrap import evaluate_with_ci

results = evaluate_with_ci(
    retriever, queries, qrels,
    ["RR", "nDCG@10"],
    n_bootstrap=1000, seed=42,
)
for spec, mr in results.items():
    hw = (mr.ci_high - mr.ci_low) / 2.0
    print(f"{spec}: {mr.value:.4f} ± {hw:.4f}")
```

The key optimisation: **retrieval runs once, bootstrap resamples cached per-query scores**. The retriever is called once; each bootstrap iteration resamples the per-query value arrays and recomputes the mean — no re-retrieval, no re-scoring.

## Five opinions

1. **Hybrid is the default, not the option.** `Pipeline` fuses BM25 + Dense via Reciprocal Rank Fusion. It implements the same `Retriever` protocol, so `evaluate(pipeline, ...)` works unchanged.

2. **Every number ships with a confidence interval.** `evaluate_with_ci()` bootstraps over queries (not retrieval — retrieval runs once), so every metric is `0.687 ± 0.045`, never a bare point estimate.

3. **Lexical baselines are not obsolete.** On SciFact, cheap BM25 alone (nDCG@10 0.662) out-ranks a dense neural retriever (0.645). Dense wins recall; BM25 wins ranking. Hybrid gets both.

4. **The `Retriever` protocol is the contract.** `search(query, k) -> list[Hit]` — that's it. BM25, Dense, ColBERT, and Pipeline all satisfy it. Your custom retriever does too.

5. **Evaluation should be reproducible, not magical.** Fixed seeds, cached datasets, checked-in scripts. `uv run evaluations/striking_number/striking_number.py` reproduces the headline number bit-for-bit.

## CLI

Three subcommands — `compare`, `evaluate`, and `generate-qrels` (stub for v0.1):

| Subcommand | Purpose |
|---|---|
| `compare` | Multiple retrievers, bootstrapped CIs, screenshot-ready markdown table |
| `evaluate` | Single retriever, point estimates or CIs |
| `generate-qrels` | Stub — reserved for a future release |

`compare` is the headline surface. Four retrievers are available: `bm25`, `dense`, `colbert`, and `hybrid` (BM25 + Dense fused via RRF). The default metric set is `RR,Recall@10,Recall@25,Recall@50,Recall@75,Recall@100`; override with `--metrics`.

## Results — the striking number

On SciFact (5,183 docs, 300 queries, bootstrap=1000, seed=42):

| Pipeline | nDCG@10 | RR | Recall@10 | Recall@100 |
|---|---|---|---|---|
| BM25 | 0.662 ± 0.048 | 0.636 ± 0.045 | 0.774 ± 0.046 | 0.876 ± 0.035 |
| Dense | 0.645 ± 0.045 | 0.611 ± 0.048 | 0.783 ± 0.048 | 0.925 ± 0.029 |
| **Hybrid (RRF)** | **0.687 ± 0.045** | **0.654 ± 0.045** | **0.822 ± 0.043** | **0.955 ± 0.023** |

Hybrid beats both single retrievers on every metric — and BM25 alone out-ranks Dense on nDCG@10/RR.

![Hybrid vs BM25 vs Dense on SciFact](evaluations/striking_number/rb-015-hybrid-striking.png)

Reproduce: `uv run evaluations/striking_number/striking_number.py`
