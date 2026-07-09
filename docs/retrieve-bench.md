# retrieve-bench

> An opinionated, vendor-neutral Python library and CLI for evaluating retrieval
> systems — where hybrid is the default, every number ships with a confidence
> interval, and lexical baselines are not obsolete.

This is the reference/orientation document for **retrieve-bench**. It covers
*what the toolkit is*, *what it can do*, and *what it should (and shouldn't) be
used for*. For the quickstart and marketing pitch, see the
[README](../README.md); for the worldview argument, see
[*After RAG: why your retrieval is still broken in 2026*](./after-rag-why-your-retrieval-is-still-broken.md).

---

## Contents

1. [What retrieve-bench is](#1-what-retrieve-bench-is)
2. [What it can do](#2-what-it-can-do)
3. [How it works — the architecture](#3-how-it-works--the-architecture)
4. [What it should be used for](#4-what-it-should-be-used-for)
5. [What it is not](#5-what-it-is-not)
6. [Design principles](#6-design-principles)
7. [Limitations and honest caveats](#7-limitations-and-honest-caveats)

---

## 1. What retrieve-bench is

retrieve-bench is a **benchmarking toolkit with strong opinions baked into the
defaults**, not a benchmark *dataset* and not a *leaderboard*.

That distinction is the whole positioning. BEIR and MTEB are static datasets
plus ranked leaderboards — they are for researchers comparing models on standard
data. retrieve-bench is for the **practitioner who has their own corpus, their
own queries, and wants to answer one question**: *given my data, which retrieval
stack should I run, and how confident should I be in that answer?*

Concretely, it is a small Python library (v0.1.0, Python ≥ 3.13) plus a
three-command CLI that:

- loads a corpus, a query set, and relevance judgements (qrels);
- builds one or more retrievers (BM25, dense, ColBERT, LLM-enriched, or a hybrid
  fused via Reciprocal Rank Fusion);
- scores each with standard IR metrics (`nDCG@k`, `RR`/`MRR`, `Recall@k`, `AP`,
  …) via [`ir_measures`](https://github.com/terrier-org/ir_measures); and
- reports every metric as `value ± half-width` from a **bootstrapped 95%
  confidence interval**, optionally rendered into a screenshot-ready comparison
  table.

It is **vendor-neutral**: the bundled retrievers are in-process open-source
models (`bm25s`, `sentence-transformers`, `pylate`), and the only thing you need
to plug in your own stack is a single method — `search(query, k) -> list[Hit]`.

It is **opinionated**: hybrid retrieval is a first-class default rather than an
afterthought, confidence intervals are on by default rather than a flag you'll
forget to set, and the lexical BM25 baseline is treated as a real contender
rather than a strawman to be beaten.

### The five opinions

These are not features bolted on as configuration. They are the load-bearing
defaults:

1. **Hybrid is the default, not the option.** `Pipeline` fuses BM25 + Dense via
   Reciprocal Rank Fusion. It implements the same `Retriever` protocol as any
   single retriever, so `evaluate(pipeline, ...)` works unchanged.
2. **Every number ships with a confidence interval.** `evaluate_with_ci()`
   bootstraps over queries (not over retrieval — retrieval runs once), so every
   metric is `0.687 ± 0.045`, never a bare point estimate.
3. **Lexical baselines are not obsolete.** On SciFact, cheap BM25 alone
   out-ranks a dense neural retriever on ranking quality. Dense wins recall;
   BM25 wins ranking. Hybrid gets both.
4. **The `Retriever` protocol is the contract.** `search(query, k) -> list[Hit]`
   — that's the whole interface. Every bundled retriever and the hybrid
   `Pipeline` satisfy it; so does any retriever you write.
5. **Evaluation should be reproducible, not magical.** Fixed seeds, cached
   datasets, atomic on-disk writes, checked-in scripts. The headline number
   reproduces bit-for-bit with `uv run evaluations/striking_number/striking_number.py`.

---

## 2. What it can do

### 2.1 Five retrievers out of the box

Every retriever implements the `Retriever` protocol (`search(query, k) ->
list[Hit]`) and takes a `{doc_id: text}` mapping at construction.

| Name | Class | Backend | What it does | Cost |
|---|---|---|---|---|
| `bm25` | `BM25Retriever` | `bm25s` | Lexical BM25 — the cheapest, hardest-to-beat baseline | Negligible |
| `dense` | `DenseRetriever` | `sentence-transformers` (`all-MiniLM-L6-v2`) | Semantic embedding search via cosine similarity | ~500 MB, fast |
| `colbert` | `ColBERTSmallRetriever` | `pylate` (`answerai-colbert-small-v1`) | Late-interaction (MaxSim) token-level matching — the strongest single-stage retriever | ~923 MB, ~10 ms/query |
| `hybrid` | `Pipeline([BM25, Dense])` | RRF fusion | BM25 + Dense fused via Reciprocal Rank Fusion (the headline default) | Sum of its arms |
| `sira` | `SIRARetriever` | `bm25s` + an LLM | LLM-enriched BM25 — index-time doc enrichment and query-time expansion (a "SIRA"-style approach) | One LLM call per query |

The retriever roster is a flat registry in `cli.py`; adding one is a single
line. `hybrid` is just a factory that composes two retrievers into a `Pipeline`.

### 2.2 Hybrid fusion and (optional) reranking

`Pipeline` chains one or more retrievers and fuses their ranked lists via
**Reciprocal Rank Fusion** (RRF, `k=60` by default):

```
score(d) = Σ  1 / (rrf_k + rank_i(d))
```

Because `Pipeline` itself implements `Retriever`, a hybrid pipeline flows through
`evaluate()`, `evaluate_with_ci()`, and the CLI exactly like a single retriever.

A `Reranker` protocol is defined (`rerank(query, hits) -> list[Hit]`) so you can
slot in a cross-encoder, an LLM-as-judge, or business-rule reordering after
fusion. No concrete reranker ships in v0.1 — the contract is what's pinned.

### 2.3 Honest metrics with confidence intervals

Two scoring entry points, both delegating the metric math to `ir_measures`:

- **`evaluate(retriever, queries, qrels, metrics)`** — point estimates only.
- **`evaluate_with_ci(..., n_bootstrap=1000, seed=42, confidence=0.95)`** — every
  metric as `value ± half-width`.

Any metric string `ir_measures` can parse works: `RR`/`MRR`, `nDCG@10`,
`Recall@100`, `AP`, `P@5`, graded-relevance variants, and so on. The retrieval
depth is auto-derived from the max `@N` cutoff across the requested metrics, so
one retriever pass satisfies them all.

The signature feature is the bootstrap, and the optimisation that makes it
practical is **bootstrap the scoring, not the retrieval**: the retriever runs
once over all queries, `ir_measures.iter_calc` caches per-query scores, and each
of the 1,000 bootstrap iterations resamples those cached arrays and recomputes a
mean. This is roughly 1,000× faster than calling `evaluate()` in a loop — and it
makes the confidence interval free enough to leave on by default.

### 2.4 A three-command CLI

| Subcommand | Purpose |
|---|---|
| `evaluate` | One retriever, point estimates or `--bootstrap N` CIs, custom `--metrics`, optional `--limit N` smoke test. |
| `compare` | Multiple retrievers, bootstrapped CIs, a screenshot-ready `±` markdown comparison table. The headline surface. |
| `generate-qrels` | Generate document-driven synthetic qrels from a folder of notes (three query styles). |

```bash
# The headline command — BM25 vs Dense vs Hybrid with CIs on SciFact
retrieve-bench compare --dataset scifact --retrievers bm25,dense,hybrid \
  --metrics nDCG@10,RR,Recall@10,Recall@100 --bootstrap 1000 --seed 42

# A single retriever with point estimates
retrieve-bench evaluate --dataset scifact --retriever bm25

# A 10-query smoke test with a custom metric set
retrieve-bench evaluate --dataset scifact --retriever hybrid \
  --metrics nDCG@10,RR --limit 10
```

`compare` renders a table like this — every cell carries a `±`:

| Pipeline | nDCG@10 | RR | Recall@10 | Recall@100 |
|---|---|---|---|---|
| BM25 | 0.662 ± 0.048 | 0.636 ± 0.045 | 0.774 ± 0.046 | 0.876 ± 0.035 |
| Dense | 0.645 ± 0.045 | 0.611 ± 0.048 | 0.783 ± 0.048 | 0.925 ± 0.029 |
| **Hybrid (RRF)** | **0.687 ± 0.045** | **0.654 ± 0.045** | **0.822 ± 0.043** | **0.955 ± 0.023** |

### 2.5 Generate your own evaluation set (qrels) with an LLM

`generate-qrels` turns a folder of frontmatter'd markdown notes into a complete,
BEIR-format evaluation set — no hand-labelling required. It is
**document-driven**: one query per surviving note, and the note *is* the known
relevant document (`rel=1` by construction). That sidesteps the self-selection
bias of endpoint-driven generation and needs no human judge.

Three query styles probe different retrieval regimes:

| Style | What the query does | What it tests |
|---|---|---|
| `keyword` | Reuses the note's own vocabulary | A sanity floor — both lexical and dense should win |
| `paraphrase` | Paraphrases the note in different surface forms | Dense's home turf |
| `conceptual` | Describes the note's concepts using **none** of its vocabulary | The discriminative test — where lexical collapse and semantic match diverge |

The conceptual style applies a post-hoc overlap filter (Jaccard) so queries that
leak the note's tokens are regenerated or dropped. The run is **resumable**: each
generated triple is appended to an on-disk JSONL cache, so a crash at note 400
loses nothing.

Generated datasets register under the `notes-keyword`, `notes-paraphrase`, and
`notes-conceptual` dataset names and load through the same BEIR reader as the
bundled datasets — no downstream special-casing.

### 2.6 Standard on-disk formats

`retrieve_bench.io` reads and writes the formats the IR ecosystem already uses:

- **BEIR directory layout** (`load_beir` / `save_beir`): `corpus.jsonl`,
  `queries.jsonl`, `qrels/test.tsv` under one directory.
- **TREC qrels** (`load_trec_qrels` / `save_trec_qrels`): a standalone 4-col
  `qid \t 0 \t docid \t rel` file.
- **JSONL** (`load_jsonl` / `save_jsonl`): the generic primitive the BEIR
  handlers are built on.

All writes are atomic (sibling temp file + `os.replace`), so an interrupted run
never leaves a partial target.

### 2.7 Bring your own retriever

The entire library is built on one contract:

```python
class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Hit]: ...
```

Implement `search` on any object and every downstream function — `evaluate`,
`evaluate_with_ci`, `Pipeline`, the CLI's `compare` — works unchanged. Your
Qdrant client, your Vespa query, your pgvector index, your fine-tuned model: wrap
it in `search`, register it in the `RETRIEVERS` dict, and it scores on the same
harness as the bundled retrievers.

### 2.8 Datasets

The CLI ships with **SciFact** bundled (5,183 docs, 300 queries, binary
relevance; downloads ~5 MB on first run, cached under
`$XDG_CACHE_HOME/retrieve-bench`). A loader for **ESCI** (Amazon Shopping
Queries Dataset, graded E/S/C/I relevance) exists, but its default download URL
is a decommissioned S3 bucket — point it at an accessible mirror or local file
via the `url` parameter. The three `notes-*` datasets are produced by
`generate-qrels`.

Adding a dataset is a one-line entry in the `DATASETS` registry; anything that
returns `(Corpus, Queries, Qrels)` qualifies.

---

## 3. How it works — the architecture

The codebase is deliberately small (~1,500 lines plus tests). Each module has
one job, and they compose through thin, value-equal dataclasses and a single
protocol.

```
                ┌─────────────┐
   notes ──┐    │  datasets/  │   scifact, esci, notes loaders
           │    └──────┬──────┘
   BEIR ───┼─→ io.py ──┤
   TREC ───┘           ▼
                ┌──────────────┐      qrels.py (generate-qrels)
                │   data.py    │ ←──  document-driven LLM qrels
                │ Corpus/Doc/  │        │
                │ Queries/Qrels│ ←──────┘
                └──────┬───────┘
                       │  {doc_id: text}
            ┌──────────┴──────────┐
            ▼                     ▼
   ┌─────────────────┐   ┌─────────────────┐
   │  retrievers/    │   │   pipeline.py   │
   │ bm25/dense/     │   │  Pipeline(RRF)  │  ← all satisfy Retriever
   │ colbert/sira    │   │  + Reranker     │
   └────────┬────────┘   └────────┬────────┘
            └────────┬────────────┘
                     ▼
              ┌──────────────┐
              │  evaluate.py │  run retriever → ir_measures run → scores
              └──────┬───────┘
                     ▼
            ┌─────────────────┐
            │  bootstrap.py   │  retrieval runs once; resample per-query
            │ evaluate_with_ci│  scores → value ± 95% CI
            └────────┬────────┘
                     ▼
            ┌─────────────────┐
            │   results.py    │  Results → screenshot-ready ± markdown
            └─────────────────┘
```

### Core data containers (`data.py`)

Thin dataclasses wrapping dicts — the three IR objects every evaluation
manipulates: `Corpus` (`doc_id -> Doc(title, text)`), `Queries`
(`qid -> text`), and `Qrels` (`qid -> {doc_id -> grade}`). They compare by
value, so a load → save → load round-trip asserts equality. No mutation API, no
indexing, no validation: the minimum surface downstream code needs.

### The contract (`retrievers/base.py`)

`Hit` is a frozen dataclass `(doc_id, score)`; `Retriever` is a
runtime-checkable `Protocol` with one method. Every concrete retriever, the
hybrid `Pipeline`, and your custom retriever are interchangeable at this layer.
The downstream modules depend on the protocol, never on a specific class.

### Scoring (`evaluate.py`, `bootstrap.py`)

`_build_run` runs the retriever over every query and collects an
`ir_measures` run (`qid -> {doc_id -> score}`), re-sorting hits by
`(-score, doc_id)` so exact-score ties break deterministically. `evaluate` hands
that run to `ir_measures.evaluator(...).calc(run)`; `evaluate_with_ci` instead
hands it to `iter_calc` to cache per-query scores, then bootstraps. No metric
math is hand-rolled — `ir_measures` handles tied scores, graded relevance, and
edge cases.

### Aggregation (`results.py`)

`Results` collects `metric ± CI` scores across multiple pipelines and renders a
markdown table — pipelines as rows, metrics as columns, each cell
`value ± half_width`. This is the visible artifact; it is what makes a
retrieve-bench table visibly different from a BEIR table.

---

## 4. What it should be used for

### Use it to answer "is this change better, or just different?"

The core use case. You're about to swap embedding models, change a chunk
strategy, add a reranker, or tune a fusion weight. retrieve-bench tells you —
with a number *and a confidence interval* — whether the new thing actually
beats the old thing, or whether the difference is inside the noise. Overlapping
CIs mean *don't ship on that signal*; non-overlapping CIs mean you have
something.

### Use it to make BM25 your honest yardstick

Before you reach for a 300 MB embedding model, run BM25. The contrarian result on
SciFact (BM25 out-ranks dense on `nDCG@10`/`RR`) is not a fluke — it is the
pattern BEIR reported across dozens of datasets. retrieve-bench makes the
lexical baseline a one-line command rather than something you skip, so "is this
neural stack beating a literal keyword match?" is always answerable.

### Use it to evaluate *your own corpus*

This is the point. BEIR tells you which model wins on BEIR's data; that often
does not transfer to your domain. retrieve-bench loads your corpus and your
queries — a hand-labelled gold set of 50–300 pairs is enough for meaningful,
bootstrapped CIs — and reports on the data you actually serve.

### Use it to generate an evaluation set when you have no qrels

If you have a corpus but no labelled queries, `generate-qrels` synthesises a
document-driven evaluation set in three styles, including a conceptual style
designed to stress the lexical/semantic divide. It's not a substitute for human
judgements on a holdout, but it's infinitely better than the default, which is
vibes.

### Use it to compare hybrid vs single retrievers without re-engineering

Because `Pipeline` is a retriever, "what does adding Dense to my BM25 buy me?" is
the same command with one extra name in `--retrievers`. The hybrid row lands in
the same table as the singles, with the same CIs, no extra code.

### Use it as a dogfood harness for retrieval experiments

The SIRA bake-off ([results](../evaluations/sira_vs_dense_smoke/sira-vs-dense-results.md),
[plan](./sira-vs-dense-notes-bakeoff.md)) is the proof: an LLM-enriched
retriever (SIRA), an LLM-generated qrels path, and three generated datasets ran
through the harness with **zero changes to the eval core**. `evaluate`,
`bootstrap`, `results`, `pipeline`, and `compare` hosted a non-trivial,
LLM-in-the-loop experiment as pure configuration. If your retrieval idea can
implement `search(query, k)`, retrieve-bench will score it.

---

## 5. What it is not

Scope discipline is a feature here. retrieve-bench evaluates **retrieval**: did
the right documents come back in the right order, and how sure are we. It is not:

- **A benchmark dataset or leaderboard.** No static corpus to top a chart on. It
  scores *your* data.
- **An LLM-output / generation-quality evaluator.** It does not judge answers,
  faithfulness, hallucination, or response quality. It judges retrieval.
- **An agent-trace or full-RAG-pipeline evaluator.** No tracing, no spans, no
  end-to-end RAG scoring. (That is `ragas`/`trulens`/`langfuse` territory.)
- **A vector database or serving stack.** Retrievers are in-process models, not
  deployed indexes. Bring your own production retriever via the `Retriever`
  protocol if you want to score what you actually serve.
- **A research framework for training models.** No fine-tuning, no model
  training loops. It measures; it does not learn.

If you find scope creeping into "evaluate the LLM's answer" or "trace the agent
trace," resist it — that's a different tool.

---

## 6. Design principles

- **One protocol, everything composes.** `search(query, k) -> list[Hit]` is the
  spine. Retriever, Pipeline, and your custom code are interchangeable.
- **Bootstrap the scoring, not the retrieval.** Retrieval runs once; the
  bootstrap resamples cached per-query arrays. CIs become cheap enough to be the
  default.
- **Never hand-roll metric math.** `ir_measures` owns tied scores, graded
  relevance, and edge cases. We build the run; it computes the scores.
- **Deterministic by construction.** Fixed seeds, deterministic tie-breaking by
  `doc_id`, atomic on-disk writes, cached datasets, checked-in scripts.
- **The defaults teach the lesson.** Hybrid is first-class; CIs are on; BM25 is
  in the default comparison. The opinions live in the defaults, not in
  configuration a user must remember to set.
- **Fail loud, not silent.** A malformed qrels grade raises rather than being
  dropped (silent loss would inflate scores). The cache is the reproducibility
  anchor; the seed is recorded alongside it.

---

## 7. Limitations and honest caveats

Retrieve-bench is rigorous-enough, not gold-standard. The honesty it asks of its
users, it asks of itself:

- **A 95% CI on a few hundred queries is not statistical certainty.** On SciFact
  the `nDCG@10` CIs for Hybrid (0.643–0.732) and BM25 (0.614–0.710) overlap. The
  headline is the point estimate and the consistent ordering, not a claimed
  separation we do not have. Treat overlapping CIs as "don't ship on this alone."
- **Independent CIs are not a significance test.** Overlapping confidence
  intervals *suggest* non-significance but don't prove it; a paired per-query
  test (bootstrapping the per-query *difference*) is the rigorous check and is
  not yet built in.
- **Bootstrap CIs assume the query set is representative.** A small or biased
  query set yields honestly narrow CIs around an unrepresentative number. No
  statistical method rescues a bad gold set.
- **Synthetic (generated) qrels are not human judgements.** `generate-qrels`
  assumes the source note is *the* answer. It is a pragmatic scaffold; a
  human-judged holdout is required before any publishable claim.
- **The bundled dense model is a floor, not a ceiling.** `all-MiniLM-L6-v2` is
  deliberately small and fast. A stronger encoder (a larger MiniLM, E5, BGE)
  could shift any single-model number. Register your own model to score what you
  actually deploy.
- **ColBERT and SIRA have real cost.** ColBERT needs torch + a 138M-param model
  (~923 MB). SIRA pays one LLM call per query at retrieval time — defensible only
  if it wins, which on the notes bake-off it did not, by a non-significant margin.
- **ESCI's download is broken upstream.** The default URL is a decommissioned S3
  bucket; supply an accessible mirror or local file.

The recurring lesson the toolkit is built to enforce: **the evaluation that
ships beats the evaluation that is perfect but never run.** retrieve-bench makes
rigorous-enough retrieval evaluation cheap enough that you'll actually do it.

---

*Reproducible: `uv run evaluations/striking_number/striking_number.py`. Source:
[github.com/eoinhurrell/retrieve-bench](https://github.com/eoinhurrell/retrieve-bench).
The CIs overlap. The contrarian beat doesn't.*
