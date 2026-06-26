## Project: retrieve-bench validation via sparse-retrieval bake-off on SciFact

### Goal

Two deliverables from one experiment: (1) a method comparison — BM25 vs. SPLADE vs. embedding-to-vocab projection — and (2) a validated `retrieve-bench` that's proven correct against published BEIR numbers. SciFact is chosen because its BM25/SPLADE results are already published, so the comparison doubles as a ground-truth calibration of the harness.

### Systems under test

1. **BM25** — lexical baseline (Tantivy or Pyserini/Anserini). Analyzer fixed and recorded.
2. **SPLADE** — learned sparse (`naver/splade-v3` or cocondenser-ensembledistil); doc-side expansion indexed into the same inverted-index backend.
3. **Embedding-to-vocab projection** — dense-encode the query with an open-weights encoder, project against the token-embedding matrix, take top-k terms, feed as a (optionally weighted) bag-of-words query into the BM25 index. The experimental arm.

---

## What retrieve-bench must support

This is the real engineering spec. The guiding principle: **the three arms must differ in exactly one place — the query transform — while sharing corpus, index backend, qrels, and evaluator.** If the harness can't isolate that single axis, the comparison is contaminated and the harness has failed its own test.

### 1. Core abstractions (interfaces)

Four pluggable interfaces, each with one job:

- **`Corpus`** — loads docs + queries + qrels for a named dataset/split. Returns stable, canonical IDs. One implementation per dataset (SciFact first). This is the only thing that knows BEIR's on-disk format.
- **`Index`** — build + search over an inverted index. Two methods: `build(docs) -> handle` and `search(terms, k) -> [(doc_id, score)]`. Both BM25 terms and SPLADE weighted terms are just `{term: weight}` maps, so **one inverted-index implementation serves both arms** — the weight defaults to 1.0/tf for BM25, comes from the model for SPLADE. This is the key design move that lets you reuse one index.
- **`QueryTransform`** — `transform(query_text) -> {term: weight}`. This is the *only* component that differs across arms: raw tokenize, SPLADE-encode, or dense→project. Everything downstream is identical.
- **`Evaluator`** — `score(run, qrels) -> metrics`. Wraps `pytrec_eval`; never hand-rolled.

A **`DocEncoder`** sibling to `QueryTransform` handles the asymmetric arms: BM25 and projection use an identity/tokenize doc encoder into the shared index; SPLADE uses its own doc encoder. Query and doc sides are separate so SPLADE's asymmetry is expressible without special-casing.

The whole experiment is then: `Corpus → DocEncoder → Index.build`, then per query `QueryTransform → Index.search → Evaluator`. An arm is a `(DocEncoder, QueryTransform)` pair over a shared `Index` type.

### 2. How to store indexed data

This is where most benchmark harnesses rot, so be deliberate. Three principles: **content-address everything, separate the expensive artifacts from the cheap results, and make a run fully reproducible from its manifest.**

Layout:

```
retrieve-bench/
  datasets/
    scifact/                  # immutable, downloaded once
      corpus.jsonl
      queries.jsonl
      qrels/test.tsv
  indexes/
    <index_hash>/             # hash of (dataset_id, doc_encoder_id, backend, build_params)
      index.bin               # the actual inverted index (Tantivy segment / Lucene dir)
      manifest.json           # everything needed to rebuild it
  runs/
    <run_id>/
      manifest.json           # arm config: index_hash, query_transform_id + params, k
      run.trec                # standard TREC run file: qid Q0 docid rank score tag
      per_query.parquet       # qid, metric, value — retained for significance tests
      metrics.json            # aggregate means
```

Key decisions:

- **Index keyed by a content hash of its inputs** (dataset + doc-encoder + backend + build params). Same inputs → same hash → reuse the build, never rebuild. SPLADE and BM25 get different hashes (different doc encoders) and thus different physical indexes; the projection arm *shares BM25's index hash exactly* because its doc side is identical — which is both efficient and a correctness guarantee that you really are querying the same index.
- **Run = manifest + TREC run file + per-query parquet.** The TREC run file is the standard interchange format and feeds `pytrec_eval` directly; keeping it on disk means you can re-score with new metrics without re-running retrieval. Per-query parquet is non-negotiable because the paired significance tests need every query's score, not the mean.
- **Store the run *before* scoring.** Retrieval (expensive, especially SPLADE encoding) and scoring (cheap) are separate stages. Persist the run file, then score it. A scoring-metric bug shouldn't cost you a re-encode.
- **Manifests are the source of truth.** A run's manifest names the index hash and the exact query-transform config; given the dataset and manifests, the entire result is reproducible. No config lives only in a notebook.

### 3. What the harness must expose for *this* experiment specifically

- A way to register multiple `QueryTransform` configs (the projection arm has k × {weighted/unweighted} × {replace/union} variants) and run them as a sweep over one shared index.
- A calibration assertion: BM25 nDCG@10 vs. the BEIR-published value within tolerance, run as a test, not eyeballed.
- Per-query score retention + a paired significance test (paired t-test or bootstrap) between any two runs.
- Cost capture: query latency p50/p95, index build time, index size on disk — recorded into the run manifest, since "cheap lexical keying" is the projection arm's entire pitch.

---

## Experiment matrix

| Arm | Doc encoder | Index (hash) | Query transform | Configs |
|---|---|---|---|---|
| BM25 | tokenize | H_bm25 | raw terms | analyzer fixed |
| SPLADE | SPLADE doc | H_splade | SPLADE encode | checkpoint fixed |
| Projection | tokenize | **H_bm25 (shared)** | dense→top-k vocab | k∈{5,10,20,50} × {weighted,unweighted} × {replace,union} |

## Metrics

Primary: **nDCG@10** (BEIR-canonical, the calibration anchor). Required also: **Recall@{10,100}**, **MRR@10**. Worth adding: MAP, Recall@1000, and the cost trio (latency p50/p95, build time, index size). Retain per-query scores for significance testing.

## What you need

- SciFact corpus (~5K), test queries (~300), qrels — BEIR distribution, **test** split confirmed.
- Published BM25 + SPLADE SciFact reference numbers for calibration.
- SPLADE checkpoint; open-weights dense encoder with readable token-embedding matrix; tokenizers.
- `pytrec_eval`.

## Hypotheses

- **H1 (calibration):** retrieve-bench BM25 nDCG@10 matches BEIR within ~±0.005. Pass/fail on the *harness*.
- **H2:** SPLADE > BM25 on nDCG@10.
- **H3:** projection-replace < BM25 (embedding alone loses lexical precision); projection-union ≈ or slightly > BM25. Projection-replace beating BM25 would be the surprising, publishable result.

Honest caveat: arm 3 is most plausibly a recall-side expansion aid, and SciFact's single-relevant-doc qrels won't reward expansion much — a denser-qrel dataset (NFCorpus, TREC-COVID) is the natural follow-up so the conclusion isn't single-dataset.

---

Want me to scaffold the four interfaces as actual code (Go or Python?) next, or start with the index-hashing + manifest layer since that's the piece that makes everything else reproducible?
