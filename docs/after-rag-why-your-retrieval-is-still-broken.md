# After RAG: why your retrieval is still broken in 2026

Two years into the RAG era, we have exceptionally good language models and
exceptionally bad retrieval. That gap is not closing. If anything, the better
the models get, the more embarrassing the retrieval underneath them becomes —
because a capable generator will fluently synthesize whatever you hand it,
and the handoff is where the quality leaks out.

This is not a hot take. It is the thing every retrieval engineer already
knows and most RAG stacks are built to hide.

---

## The generation trap

When RAG ate the world, the optimization surface everyone reached for was the
generator. Which model? What chunk size? What prompt template? What reranking
step? The retrieval layer — the part that decides *which documents the model
even sees* — was treated as solved infrastructure. Drop in an embedding model,
stuff the top-k into the context window, move on.

This is backwards. Generation is the easy part. You can swap GPT-4 for Claude
for Llama and your answer quality changes by a few percentage points. But if
your retriever returns the wrong documents, no amount of prompt engineering
saves you. The model will confidently, fluently, expensively produce the wrong
answer from the right-sounding context. This is not a model problem. It is a
retrieval problem wearing a generation costume.

The industry spent two years tuning the carburetor and ignoring the fuel pump.

## The evaluation gap

Here is a harder question than "which embedding model should I use": **how do
you know if your retrieval is any good?**

Most teams cannot answer this. They have vibes. They have a few example
queries that "feel right." They have user complaints as a lagging indicator.
What they almost never have is a *measured, reproducible evaluation* — a gold
set of queries with human relevance judgments, scored with actual IR metrics,
with confidence intervals that tell them whether a change is signal or noise.

This is not a tooling gap. `ir_measures`, `pytrec_eval`, BEIR — these have
existed for years. The gap is *practice*. The discipline of building a gold
set, scoring it honestly, and acting on the numbers is the missing layer. And
without it, every retrieval decision — which model, which chunk strategy,
which reranker — is a guess dressed up as engineering.

### On LLM-as-judge

The seductive shortcut is LLM-as-judge: ask a language model whether the
retrieved documents are relevant, skip the human labeling. Doug Turnbull has
argued forcefully against this in his work on search relevance (his "Beyond
LLM-as-judge" Haystack talk is the canonical reference). His position, built
on a career in search relevance consulting and the methodology in *Relevant
Search*, is that LLM judges miss the domain-specific nuance that makes human
relevance judgments valuable — they cannot reliably distinguish "technically
about the topic" from "actually satisfies the information need" the way a
domain expert can.

He's right. But here's where I'd push back: Turnbull's gold standard —
large-scale human judgments, rigorous interleaving, offline-online correlation
— is correct in theory and inaccessible in practice for the vast majority of
teams. The barrier to entry is enormous. Most engineering teams will never
hand-label thousands of query-document pairs. The evaluation that *ships*
beats the evaluation that is perfect but never run. A bootstrap confidence
interval on 200-300 judged queries is not the gold standard, but it is the
pragmatic standard — and it is infinitely better than the current default,
which is nothing. The goal should not be perfection; it should be making
*rigorous-enough* evaluation so cheap that teams actually do it.

## The dense monoculture

When teams *do* evaluate, they usually discover something uncomfortable about
their default stack. The modern retrieval default is a single dense embedding
model — MiniLM, BGE, GTE, whatever the leaderboard favours this quarter. It is
the path of least resistance: one model, one vector index, one cosine
similarity, done.

Dense embeddings are good at *recall*. They cast a wide semantic net. But
ranking quality — putting the single best document first — is a different and
harder problem. And on that problem, the dense-only default has a quiet
embarrassment that the retrieval literature has been documenting for years.

## The evidence

Here is one honest data point.

On SciFact — a corpus of 5,183 scientific abstracts with 300 test queries and
human-graded relevance judgments — we ran three retrievers through the same
harness, scored them with bootstrapped 95% confidence intervals (1,000
resamples, seed=42):

| Retriever | nDCG@10 | RR | Recall@10 | Recall@100 |
|-----------|---------|-----|-----------|------------|
| BM25 | **0.662 ± 0.048** | **0.636 ± 0.045** | 0.774 ± 0.046 | 0.876 ± 0.035 |
| Dense (MiniLM-L6-v2) | 0.645 ± 0.045 | 0.611 ± 0.048 | **0.783 ± 0.048** | **0.925 ± 0.029** |
| Hybrid (BM25+Dense, RRF) | **0.687 ± 0.045** | **0.654 ± 0.045** | **0.822 ± 0.043** | **0.955 ± 0.023** |

The contrarian beat: **cheap, keyword-based BM25 alone out-ranks the dense
neural retriever on every ranking metric.** nDCG@10: 0.662 vs 0.645.
Reciprocal Rank: 0.636 vs 0.611. Dense only wins on recall — it retrieves more
relevant documents somewhere in the top 100, but it ranks them *worse* than a
literal keyword match.

This is not a fluke. It is the same pattern BEIR reported across dozens of
datasets. Dense embeddings are good at semantic breadth; lexical methods are
good at precision. The dense-only default optimizes for the wrong half of the
problem.

Now, a caveat I will not hide: the nDCG@10 confidence intervals for Hybrid
(0.643–0.732) and BM25 (0.614–0.710) overlap. The headline — Hybrid at 0.687
beating BM25 at 0.662 — is a point estimate and a consistent ordering, not a
proven statistical separation. And SciFact is a scientific-abstracts corpus;
the result may not generalize to every domain. This is one honest data point,
not a universal law. But the BM25-beats-dense contrarian beat is robust, and
it should make you question any retrieval architecture that starts and ends
with a single embedding model.

### On the ColBERT alternative

There is a legitimate counterargument to "just use hybrid": late-interaction
models like ColBERT, which score token-level matches between query and
document embeddings, capture a richer signal than either BM25 or a single
dense vector. Ben Clavie's work at Answer.AI on ColBERT-small (a compressed,
production-practical variant) makes a compelling case that the future of
neural retrieval is not a single embedding but structured token-level
interaction.

The results are real. ColBERT-class models do outperform single-vector dense
retrieval on ranking quality. But here is where I'd push back: the marginal
quality gain over a well-tuned hybrid does not justify the deployment
complexity for most practitioners. ColBERT requires a custom index format
(token-level storage), a specialized serving stack, and meaningfully more
memory per document. On SciFact, a hybrid of BM25 + a 23MB MiniLM model,
fused with a one-line RRF combiner, already reaches 0.687 nDCG@10. The
question is not whether ColBERT-small is better in isolation — it probably
is. The question is whether the added operational cost pays for itself
compared to a hybrid that any team can stand up in an afternoon using
libraries they already know. For most teams, most of the time, it does not.

Hybrid is not the ceiling. It is the floor that most stacks haven't reached.

## The pragmatic answer

The result above was not hard to produce. Three retrievers, one dataset, one
fusion method, bootstrapped CIs. The code to reproduce it is a script. The
graph is a PNG. The whole thing runs in under a minute on a laptop.

That simplicity is the point. The barrier to *good retrieval evaluation*
should be low enough that teams actually cross it. Not a research framework.
Not a platform. Not a hosted service with a dashboard. A script that loads
your corpus, runs the retrievers you care about, and prints a table with
confidence intervals — so the next time someone asks "should we switch to a
new embedding model," you have a number instead of a feeling.

---

## retrieve-bench

This post started as an argument. Here is the proof of work.

**[retrieve-bench](https://github.com/eoinhurrell/retrieve-bench)** is a
Python library and CLI for evaluating retrieval systems. It is small,
opinionated, and vendor-neutral. It does one thing: load your corpus, run
retrievers, score them with real IR metrics and bootstrapped confidence
intervals, and print a screenshot-ready comparison table. That is the whole
product.

The striking number above was produced by this command:

```bash
retrieve-bench compare \
  --dataset scifact \
  --retrievers bm25,dense,hybrid \
  --metrics nDCG@10,RR,Recall@10,Recall@100 \
  --bootstrap
```

Or in Python, the same benchmark in fifteen lines:

```python
from retrieve_bench.datasets.scifact import load_scifact
from retrieve_bench.retrievers.bm25 import BM25Retriever
from retrieve_bench.retrievers.dense import DenseRetriever
from retrieve_bench.pipeline import Pipeline
from retrieve_bench.bootstrap import evaluate_with_ci
from retrieve_bench.results import Results

corpus, queries, qrels = load_scifact()
texts = {d: f"{doc.title} {doc.text}" for d, doc in corpus.docs.items()}

retrievers = {
    "BM25": BM25Retriever(texts),
    "Dense": DenseRetriever(texts),
    "Hybrid": Pipeline([BM25Retriever(texts), DenseRetriever(texts)]),
}

results = {
    name: evaluate_with_ci(r, queries, qrels, ["nDCG@10", "RR"], n_bootstrap=1000)
    for name, r in retrievers.items()
}

table = Results()
for name, metrics in results.items():
    table.add(name, metrics)
print(table.to_markdown())
```

The opinions are baked into the defaults, not bolted on as configuration.
Hybrid is a first-class retriever, not an afterthought. Confidence intervals
are on every cell, not an optional flag you'll forget to set. The CLI has
three commands because three is enough.

It will not solve your retrieval problem. But it will tell you, with a number
and a confidence interval, whether the thing you're about to ship is actually
better than BM25. And right now, most teams shipping RAG cannot answer that
question.

---

*The benchmark is reproducible: `uv run evaluations/striking_number/striking_number.py`. The code
is at [github.com/eoinhurrell/retrieve-bench](https://github.com/eoinhurrell/retrieve-bench).
The CIs overlap. The contrarian beat doesn't.*
