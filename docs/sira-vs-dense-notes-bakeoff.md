---
title: "SIRA vs. dense retrieval on a personal Zettelkasten — bake-off plan"
date created: 2026-06-26
tags:
  - project
  - retrieval
  - retrieve-bench
  - llm
  - zettelkasten
type: plan
status: draft
---

# SIRA vs. dense retrieval on a personal Zettelkasten

> Test whether retrieve-bench is flexible enough to host an LLM-enriched
> retrieval bake-off on a personal note corpus, then extend it where it isn't.

## What we're actually testing

Facebook's **SIRA** ("Superintelligent Retrieval Agent") compresses
multi-round exploratory search into one corpus-discriminative action. Concretely:

- **Index time:** an LLM enriches each document with *missing* search vocabulary
  (synonyms, layperson terms, alternate names) absent from the doc text.
- **Query time:** the same LLM predicts evidence vocabulary the query omitted.
- **Corpus statistics as tool calls:** proposed terms are filtered against the
  index (drop absent / overly-common / non-discriminating terms).
- **Final retrieval:** one weighted BM25 call over `original_query + validated_expansion`.

The claim is that this beats dense embeddings. We test that claim on a real,
messy, personal corpus — 423 Zettelkasten permanent notes under `data/notes/` —
where the vocabulary gap is genuine (notes use the author's own idiosyncratic
terminology; a searcher often won't).

The two arms under test:

1. **Dense (vector search)** — a small, local, CPU-compatible embedding model
  behind an HTTP server, whole-note indexing, no chunking. The baseline.
2. **SIRA** — LLM-enriched BM25. The challenger.

Both are evaluated against **three styles of synthetic qrels**, because the
hypothesis is style-dependent:

- **keyword** — query uses the document's own keywords. Both arms should win
  easily; this is a sanity floor.
- **paraphrase** — query paraphrases document elements without exact terms.
  Dense's home turf.
- **conceptual** — query asks for the document's *concepts* using none of the
  document's vocabulary. **This is the discriminative test.** If SIRA's pitch
  holds, it should win here; if dense's pitch holds, dense should win here.
  Keyword and paraphrase are controls; conceptual is the experiment.

---

## Flexibility assessment: the eval core stays untouched

The whole project doubles as a stress-test of retrieve-bench's core design
thesis — *the `Retriever` protocol is the contract*. The thesis predicts that
almost all the work lives in new leaves (retrievers, an ingest path, a qrels
generator, an LLM client) and almost none touches the core. Mapping the use
case onto the codebase as it actually exists confirms that prediction:
`evaluate`, `bootstrap`, `results`, `pipeline`, and the `compare` CLI are not
modified by any of the three plans below.

This assessment is against the codebase as built — not the aspirational
5-interface design sketched in `query-testing.md`, which was never implemented.

### Zero core changes — the protocol carries the load

| Concern | Why it just works |
|---|---|
| Two new retrieval stacks | Each is one class implementing `search(query, k) -> list[Hit]`. `evaluate`, `evaluate_with_ci`, `Pipeline`, `Results`, and the `compare` CLI consume it unchanged. |
| Local notes corpus | Ingest notes → BEIR dir, register a `load_beir(dir)` entry in the `DATASETS` registry. No new abstraction. |
| Three qrel styles as three datasets | `notes-keyword` / `notes-paraphrase` / `notes-conceptual`, each a BEIR dir. `compare --dataset notes-conceptual --retrievers dense,sira` works with no CLI change. |
| Stratified comparison table | Run `compare` once per style; the signature `±` CI table gives honest per-style numbers. |

### Small patterns needed, not new abstractions

| Concern | Resolution |
|---|---|
| `RETRIEVERS` registry types constructors as `Callable[[Mapping[str, str]], Retriever]`; service-backed retrievers need server URLs / model names. | Read env vars inside the factory (`VOYAGER_URL`, `LMSTUDIO_BASE_URL`, `OPENSEARCH_URL`). Signature unchanged; the registry type stays stable. |
| Service-backed index persistence. Enriching 423 docs via LLM or building a Voyager index is expensive and must not redo per `compare` run; in-process retrievers rebuild in-memory at construction. | Each service retriever caches its built artifact to disk (`$XDG_CACHE_HOME/retrieve-bench/...`) keyed by a content hash of inputs, and skips rebuild on cache hit. The hashing instinct is borrowed from `query-testing.md` but kept inside each retriever — no shared Index/Manifest layer. |

### Genuine capability gaps

| Gap | Why it matters |
|---|---|
| `generate-qrels` is a stub (`cli.py`); no qrels-generation exists anywhere. | The entire evaluation depends on synthetic qrels. Without generation there is nothing to evaluate. |
| No LLM-client abstraction. | Both qrels generation and SIRA's index/query expansion call an LLM via LM Studio's OpenAI-compatible API. A shared thin client is the natural extraction. |
| No corpus-ingestion for non-BEIR sources. | `io.py` reads BEIR dirs; nothing reads a folder of frontmatter'd markdown into a `Corpus`. |

---

## Shared design (applies to all three plans)

### Corpus definition & filtering

A note's indexable unit is the **whole note** (no chunking — a hard constraint
of the dense arm, adopted by both arms for a fair comparison):

- `doc_id` = the frontmatter `id` (e.g. `20260210120900`).
- Indexable text = `"{title} {body prose}"`. Strip `## Connections` / `## INBOX`
  wikilink sections from the indexed text (they're structural metadata, not
  content a searcher queries for); keep the `# H1` title and prose body. Tags
  are **excluded** from indexable text for both arms (they'd trivially solve
  the conceptual queries and contaminate the test).
- **Length filter applied once, before qrels generation**, so both arms are
  evaluated on identical `(corpus, queries, qrels)`. With 423 notes and ~177
  exceeding 512 words, a `max_words` threshold (configurable; suggest **256
  words** → ~170 surviving notes, comfortably under a 512-token MiniLM-class
  window with headroom) keeps the dense arm's whole-note assumption valid.
  Record the threshold; it is a load-bearing parameter.

### Qrels shape — and why it changes the metric story

Standard synthetic approach: **one query per surviving note**, qrel =
`{note_id: 1}`. Produces a BEIR dir per style.

This choice has a consequence that drives the metric set below: with a single
relevant document per query, graded relevance collapses to binary, and the
ranking metrics (nDCG@10, RR) stop measuring *ranking quality* and start
measuring *hit/miss at a cutoff* — which is what Recall@k already measures.
Under one-doc binary qrels, nDCG@10 ≈ RR@10 ≈ "did the one relevant doc land in
the top 10." So this bake-off is, honestly, primarily a **Recall@k test**.

Two honest options, and the choice is load-bearing:

1. **Accept it.** Frame the bake-off as Recall-first: a five-level Recall
   ladder (@5/10/25/50/100) as primary signal, plus MRR (untruncated
   reciprocal rank) to capture where the one relevant note ranks. Drop nDCG
   from the headline set — under single-doc binary qrels it collapses to a
   Recall@10 proxy and adds noise. Cheapest.
2. **Enrich the qrels to multi-relevant.** For each generated query, also judge
   the note's explicit `## Connections` neighbours as relevant (grade 1),
   restoring graded relevance so nDCG/RR regain meaning. More faithful, more
   generation cost, and it leans on the very link structure we stripped from
   the indexable text (a clean separation: links inform qrels, not retrieval).

**Decision: start with option 1** (ship the bake-off fast, report honestly);
move to option 2 only if the conceptual-style result is too coarse to read.

Other limitations to record:

- Single-doc qrels test "can the retriever recover the source note from a
  derived query" — easier than true ad-hoc retrieval, and assumes
  single-note relevance.
- Hold out a **50–100-pair human-judged gold subset** (the project doc's
  Phase-0 philosophy) to sanity-check that synthetic rankings correlate with
  human judgement. Not blocking for the bake-off, but blocks any publishable
  claim.

### LLM client (shared, extracted once)

`retrieve_bench/llm.py` — a thin `LLMClient` over an OpenAI-compatible
chat-completions endpoint (LM Studio default `http://localhost:1234/v1`):

- `expand(prompt_template, text, max_n) -> list[str]` — runs the
  document-enrichment / query-expansion / qrels-generation prompt, parses the
  `{"keywords": [...]}` JSON, returns terms.
- `base_url` / `model` / `timeout` from env (`LMSTUDIO_BASE_URL`,
  `LMSTUDIO_MODEL`), overridable in the constructor for tests.
- **JSON-parse is defensive:** LM Studio occasionally wraps JSON in prose or
  adds fences; strip, then `json.loads`, then fall back to a regex extract. A
  malformed response returns `[]` and logs — never raises mid-batch.
- No SDK dependency — `httpx` (add to `pyproject.toml`). Keeps the surface
  narrow.

This client is the *one* shared extraction. Both qrels-gen and SIRA depend on
it. Build it first, in the retrieve-bench-extensions plan.

### Metric set

`MRR, Recall@5, Recall@10, Recall@25, Recall@50, Recall@100` with bootstrapped
CIs (`--bootstrap 1000`, seed fixed). Per the qrels-shape note above, **the
five-level Recall ladder is the primary signal** under option-1 single-doc
qrels; `MRR` (`ir_measures`' untruncated `RR`, averaged over queries) captures
*where* the one relevant note ranks. nDCG@10 is dropped from the headline set
(it collapses to a Recall@10 proxy under single-doc binary qrels) but can be
added back if option 2 restores graded relevance. Run **per style** — the
style-stratified table is the result.

### Conventions (from the existing codebase)

Strict mypy (zero `# type: ignore`), Ruff line-length 100, Python 3.13, `uv`
deps, atomic writes via the existing `_atomic_write_text`, conventional
commits, ticket-driven RB-NNN workflow, "start inline, extract on reuse."

---

# Plan A — retrieve-bench extensions (the flexibility gaps)

**Goal:** close the three genuine gaps so the bake-off can run. *Must land
first* — Plans B and C produce retrievers that are useless without generated
qrels and a registered local corpus.

**Branch:** `feat/RB-020-qrels-and-notes`. Likely split into 3–4 tickets
(RB-020 ingest, RB-021 qrels-gen, RB-022 llm-client, RB-023 CLI wiring);
detail below is per-ticket-shaped.

## A.1 — Notes ingestion → `Corpus` (RB-020)

**New module:** `src/retrieve_bench/datasets/notes.py`

- `load_notes(notes_dir, *, max_words=256) -> Corpus` — walk `*.md`, parse
  frontmatter (`id`, `title`, `tags`), extract title + body prose, drop the
  `## Connections` / `## INBOX` / `## Source` sections, enforce the length
  filter, return a `Corpus` keyed by `id`.
- Frontmatter parsing: stdlib only (the notes are clean YAML headers; a regex
  or a tiny manual parser avoids a `pyyaml` dep). If a note lacks `id`, skip +
  log (don't fabricate).
- **Deterministic ordering:** sort by `id` so corpus hashing and qrels
  generation are reproducible.
- Tests: parse a 3-note toy fixture (one over-length, one missing id, one
  clean) asserting filtering + keying. No network.

## A.2 — Shared LLM client (RB-021)

**New module:** `src/retrieve_bench/llm.py` (+ `httpx` dep)

- `LLMClient` as specified in *Shared design*. Pure stdlib + httpx; no SDK.
- Tests: mock the httpx transport; assert JSON-parse handles clean JSON,
  fenced JSON, and garbage (returns `[]`).

## A.3 — Qrels generation (RB-022) — the big one

**New module:** `src/retrieve_bench/qrels.py`

- `generate_qrels(corpus, client, *, style, seed) -> tuple[Queries, Qrels]`
  where `style ∈ {"keyword", "paraphrase", "conceptual"}`. For each `Doc`,
  build the style-specific prompt, call `client`, take the model's emitted
  query string as the query, set `qrels[qid][doc_id] = 1`.
- **Three prompt templates**, one per style. The conceptual template is the
  load-bearing one — it must instruct the model to produce a query about the
  note's *concepts* while **explicitly forbidding** any token that appears in
  the note (enforced post-hoc: drop generated queries whose tokens overlap the
  doc above a threshold, and regenerate). The keyword template inverts this
  (require high overlap); paraphrase sits between.
- **Resumability:** LLM calls are expensive (170 notes × 3 styles = ~510
  calls). Write each `(qid, query, doc_id)` triple to an append-only JSONL as
  it's produced (`data/qrels-cache/{style}.jsonl`), atomically. On restart,
  load existing triples and skip already-done doc ids. A crashed run at note
  400 loses nothing.
- **Determinism:** pass `seed` into the prompt where the backend supports it
  and record it; note that LM Studio determinism is model-dependent, so the
  cached JSONL is the real source of reproducibility.

**New CLI subcommand** (replaces the stub in `cli.py`):

```
retrieve-bench generate-qrels \
  --notes-dir data/notes \
  --style conceptual \
  --out data/datasets/notes-conceptual \
  --max-words 256 \
  --seed 42
```

Writes a full BEIR dir (`corpus.jsonl` + `queries.jsonl` + `qrels/test.tsv`)
via the existing `save_beir`, so the output is consumable by `load_beir` and
the `DATASETS` registry unchanged.

Tests: monkeypatch `LLMClient` to return canned queries; assert the BEIR dir
round-trips through `load_beir` and that the qrel for each query points at its
source doc.

## A.4 — Register the three datasets (RB-023)

In `cli.py`'s `DATASETS` registry:

```python
DATASETS["notes-keyword"]      = lambda: load_beir("data/datasets/notes-keyword")
DATASETS["notes-paraphrase"]   = lambda: load_beir("data/datasets/notes-paraphrase")
DATASETS["notes-conceptual"]   = lambda: load_beir("data/datasets/notes-conceptual")
```

(Path via env var `RETRIEVE_BENCH_DATA` so it's not hardcoded to this repo.)
After this, **`compare --dataset notes-conceptual --retrievers bm25` works
with zero further CLI changes** — the flexibility checkpoint.

## A.5 — Out of scope for Plan A

- The Voyager and SIRA retrievers (Plans B, C).
- A shared Index/Manifest/cache layer (deferred until a third retriever needs it).
- Human gold-set tooling (separate, non-blocking).
- Config-file/TOML layer (env vars suffice).

## A.6 — Risks

- **Conceptual-query quality.** If the LLM can't generate truly
  vocabulary-disjoint queries, the discriminative test is invalid. Mitigation:
  the post-hoc overlap filter + a manual eyeball of 20 conceptual queries
  before running the bake-off. If they fail the eyeball, iterate the prompt
  before proceeding.
- **LM Studio determinism.** Caches (A.3) are the real reproducibility anchor.
- **Qrels generator as a new opinion surface.** retrieve-bench's brand is
  "evaluate retrieval, nothing else." Qrels *generation* edges toward scope
  creep. Keep it minimal, clearly fenced as a *utility* subcommand, and do not
  let it grow prompt-tuning UI. The manifesto's scope-discipline warning
  applies.

---

# Plan B — the dense (vector search) stack

**Goal:** a `VoyagerRetriever` implementing the `Retriever` protocol, backed by
a local CPU embedding model served over HTTP, whole-note indexing. The
baseline arm. **Independent of Plan C; can proceed in parallel once Plan A is
in.**

**Branch:** `feat/RB-024-voyager-retriever`.

## B.1 — The embedding server (out of repo)

**Decision: a ~30-line FastAPI/Starlette app** wrapping `sentence-transformers`,
run via `uv run`, exposing `POST /embed { "texts": [...] } -> { "vectors": [[...]] }`.
Simplest; reuses the model `DenseRetriever` already downloads.

TEI / Infinity / text-embeddings-router are heavier, more production-realistic
alternatives — adopt only if the FastAPI app proves limiting. The retriever
must assume only the `/embed` contract, not a specific server; pin that
contract in this plan before building the retriever.

## B.2 — The retriever (RB-024)

**New module:** `src/retrieve_bench/retrievers/voyager.py`

- `VoyagerRetriever(corpus: Mapping[str, str], *, embed_url, model_name, ef_construction, ...)`
  reading `VOYAGER_URL` / `VOYAGER_MODEL` from env with constructor overrides
  for tests.
- **Construction (index time):** batch-embed all doc texts via `POST /embed`,
  build a Spotify **Voyager** HNSW index in-memory, keep `doc_ids` aligned.
  Persist the built index to
  `$XDG_CACHE_HOME/retrieve-bench/voyager/<hash>/` keyed by
  `hash(corpus_keys + model_name + params)`; skip rebuild on hit (the
  persistence concern from the flexibility assessment).
- **`search(query, k)`:** embed the single query, `voyager.explore` for top-k,
  return `list[Hit]` with cosine scores. Empty corpus → `[]` (mirror
  `DenseRetriever`'s contract).
- Add `voyager` to the `RETRIEVERS` registry in `cli.py`.

**Dep:** `voyager` (Spotify) added to `pyproject.toml`. It ships wheels with
native bindings; confirm CPU-only build works on the target machine.

## B.3 — Tests

- Unit: monkeypatch the HTTP embed call with a deterministic stub (identity
  vectors), assert `search` returns docs in `doc_id` order for an identity
  embedding; assert empty-corpus contract; assert cache hit skips rebuild (use
  a fake cache dir).
- Integration (marked `@pytest.mark.network` / skipped in CI like the SciFact
  tests): build a real Voyager index over a 5-note toy corpus via a stub
  embedder, assert `search` returns sensible ranks.

## B.4 — Risks

- **Voyager CPU/native-build friction** on the dev machine. Fallback: the
  existing in-process `DenseRetriever` is a drop-in baseline if Voyager proves
  painful — it already satisfies the protocol. Keep Voyager for the
  serving-realism story; fall back to `DenseRetriever` to unblock the bake-off.
- **The `/embed` contract drift** between dev and any production server. Pin
  the contract in the plan doc; the retriever validates response shape.

---

# Plan C — the SIRA stack

**Goal:** a `SIRARetriever` implementing the `Retriever` protocol: LLM-enriched
documents at index time, LLM-expanded queries at search time, a single weighted
BM25 retrieval. The challenger arm. **Independent of Plan B.**

**Branch:** `feat/RB-025-sira-retriever`.

## C.1 — BM25 backend

**Decision: `bm25s`, in-process.** Index `original_text + " " + enriched_terms`;
bm25s supports weighted term queries for query-side expansion (down-weight
expansion terms vs. original). Zero new services, zero docker; reuses
`BM25Retriever`'s backend.

The corpus-statistics filtering step (C.4) is approximated with in-process
term-frequency dicts computed from the enriched corpus, rather than the
paper's native OpenSearch df queries. This reduces fidelity to the paper's
*interactive* tool-call loop (we filter in one pass, not iteratively) —
acceptable for a first bake-off. **OpenSearch (docker) is the recorded
fallback** if bm25s can't express the weighting/filtering SIRA needs; see
Open question 1.

## C.2 — Index-time enrichment (RB-025)

In `SIRARetriever.__init__`:

- For each doc, call `LLMClient.expand(doc_enrichment_prompt, doc_text, max_n)`
  using the provided index-time prompt → up to 10 novel terms.
- **Cache** the enriched corpus to
  `$XDG_CACHE_HOME/retrieve-bench/sira/<hash>/enriched.jsonl`, keyed by
  `hash(corpus_keys + model_name + prompt_hash)`. Skip re-enrichment on hit.
  (423+ LLM calls must not redo per `compare` run.)
- Build a `bm25s.BM25` index over `original_text + " " + " ".join(enriched_terms)`
  per doc. Persist the bm25s index alongside the enriched corpus.

## C.3 — Query-time expansion

In `SIRARetriever.search(query, k)`:

- `LLMClient.expand(query_expansion_prompt, query, max_n)` → up to 10 novel
  terms. No per-query caching: the query set is fixed and small (~170 × 3), so
  the call cost is bounded and caching adds complexity for no gain.
- Compose the weighted BM25 query: original query tokens at weight 1.0,
  expansion terms at a down-weight `alpha` (start `alpha=0.5`; make it a
  constructor param). bm25s's weighted-query API or a manual term-repetition
  approximation.
- Retrieve top-k, return `list[Hit]`.

## C.4 — Corpus-statistics filtering (the "tool calls" step)

The paper filters proposed expansion terms against corpus stats: drop terms
absent from the index, overly common (df above a ceiling), or
non-discriminating (df below a floor / too rare to create retrieval margin).

- Compute a term → `df` map from the enriched corpus at index time (cheap;
  one pass).
- In `search`, after LLM expansion and before the BM25 call, filter each
  proposed term: keep iff `min_df <= df(term) <= max_df`. Defaults
  `min_df=2`, `max_df=0.3 * N`. Constructor-configurable.
- This is the bm25s-approximation of OpenSearch's native df queries. Note in
  the plan that fidelity to the paper's *interactive* tool-call loop is
  reduced (we filter in one pass, not iteratively) — acceptable for a
  first bake-off; the iterative version is the OpenSearch escalation case.

## C.5 — Registry + env

- Add `sira` to the `RETRIEVERS` registry.
- Env: `LMSTUDIO_BASE_URL`, `LMSTUDIO_MODEL` (shared with qrels-gen),
  `SIRA_ALPHA`, `SIRA_MIN_DF`, `SIRA_MAX_DF`. Constructor overrides for tests.

## C.6 — Tests

- Unit: monkeypatch `LLMClient.expand` to return fixed term sets; assert the
  enriched index contains the terms; assert df-filtering drops terms outside
  bounds; assert `search` returns ranked hits. No network, no real LLM.
- A "prompt contract" test: assert the two provided prompts (doc-enrichment,
  query-expansion) render without error for a toy doc/query and parse cleanly
  under a mocked JSON response.

## C.7 — Risks

- **Prompt fidelity.** The two prompts are the heart of SIRA. Use the prompts
  *as provided* verbatim; do not "improve" them for the first run — the bake-off
  tests the paper's method, not a variant. Prompt iteration is a *separate*
  later experiment.
- **`alpha` / df thresholds are unprincipled.** Defaults are guesses; sweep
  `alpha ∈ {0.3, 0.5, 0.7}` as a secondary result. Record that this makes SIRA
  a small hyperparameter search, not a single point — an honest caveat.
- **LLM latency at index time.** ~170 docs × one call each, cached once.
  Acceptable; resumability via the enriched-corpus cache.
- **bm25s weighted-query limits.** If bm25s can't express the weighting
  cleanly, escalate to OpenSearch (C.1 fallback).

---

# The bake-off (after A, B, C land)

## Sequence

1. **Generate qrels** (once per style):
   ```
   for style in keyword paraphrase conceptual; do
     retrieve-bench generate-qrels \
       --notes-dir data/notes --style $style \
       --out data/datasets/notes-$style --max-words 256 --seed 42
   done
   ```
2. **Eyeball 20 conceptual queries.** Gate: if they're not genuinely
   vocabulary-disjoint, iterate the prompt before proceeding (A.6 risk).
3. **Run the comparison** (once per style):
   ```
   for style in keyword paraphrase conceptual; do
     retrieve-bench compare \
       --dataset notes-$style \
       --retrievers bm25,dense,voyager,sira \
       --metrics MRR,Recall@5,Recall@10,Recall@25,Recall@50,Recall@100 \
       --bootstrap 1000 --seed 42
   done
   ```
   (`bm25` and `dense` are the existing in-process baselines — include them so
   the table has the full lexical/dense/enriched-lexical/ANN-dense picture.)
4. **Assemble the stratified table** (manual or a small script): rows =
   retrievers, columns = metrics, **one block per style**. The conceptual
   block is the headline.

## Hypotheses

- **H1 (sanity):** On *keyword* qrels, BM25 ≥ all others. If not, the harness
  or qrels are broken — stop and debug before trusting anything else.
- **H2 (dense home turf):** On *paraphrase*, dense (MiniLM/Voyager) > BM25.
- **H3 (the experiment):** On *conceptual*, **SIRA > dense** on Recall@10
  (and across the Recall ladder). This is the SIRA-pitch test. The contrarian
  outcome (dense ≥ SIRA on conceptual too) is the publishable one — "LLM query
  expansion didn't beat embeddings on personal-note conceptual retrieval" is
  a real, useful negative result.
- **H4 (cost):** Record SIRA index-build cost (LLM calls, wall time) vs.
  dense/Voyager build cost, into the writeup. SIRA's pitch must be weighed
  against ~170 LLM calls at index time + 1 per query.

## Deliverable

A short writeup (`evaluations/sira_vs_dense_smoke/sira-vs-dense-results.md`) with the stratified `±` table,
the cost accounting, and an honest read of H1–H4 — including CI overlap. This
is the artifact; it doubles as a retrieve-bench dogfooding case study for the
manifesto track.

---

## Sequencing summary

```
Plan A (retrieve-bench extensions) ──┬── Plan B (Voyager/dense)  ──┐
   RB-020 ingest                      │   RB-024 voyager retriever   ├── bake-off
   RB-021 llm client                  │                              │   (generate-qrels
   RB-022 qrels gen ── the gate       └── Plan C (SIRA) ─────────────┘    + compare × 3 styles
   RB-023 dataset registry                RB-025 sira retriever           + stratified table)
```

Plan A is the gate (qrels + corpus). B and C are independent and parallelisable
once A lands. The bake-off is a half-day once all three are in.

## Decisions made (resolved inline, recorded here)

- **SIRA BM25 backend:** `bm25s` in-process; OpenSearch is the fallback if
  bm25s can't express the weighting/filtering (C.1).
- **Embedding server:** ~30-line FastAPI app over `sentence-transformers`;
  TEI/Infinity only if it proves limiting (B.1).
- **Qrels shape:** single-doc binary, option 1 (Recall-first framing); upgrade
  to multi-relevant (option 2) only if the conceptual result is too coarse.
- **Per-query caching in SIRA:** none — query set is fixed and small.

## Open questions still to resolve

1. **`max_words` threshold.** Proposed 256 (~170 surviving notes); confirm the
   chosen embedding model's real context window before locking it.
2. **Human gold subset timing.** Deferred for the first bake-off; required
   before any publishable claim.
3. **Does qrels generation belong in retrieve-bench at all?** In-repo as a
   clearly-fenced utility subcommand, kept minimal — it is the one piece that
   risks scope creep against the manifesto's "evaluate retrieval, nothing else"
   discipline. Revisit after the bake-off.
