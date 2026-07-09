# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

retrieve-bench is an opinionated, vendor-neutral toolkit for **evaluating** retrieval systems (BM25, dense, ColBERT, hybrid). It is *not* a search engine — it scores retrievers against labelled queries with IR metrics and bootstrapped 95% confidence intervals. Python ≥3.13, uv-managed, `src/` layout. Package name `retrieve-bench`, import name `retrieve_bench`. Not on PyPI — consumed as a git dependency.

## Commands

```bash
uv sync --all-extras                              # install (heavy first run: torch via sentence-transformers/pylate)
uv run ruff check .                               # lint (line-length 100; rules E/F/I/UP/B)
uv run mypy src tests                             # typecheck (strict)
uv run pytest                                     # full test suite (always-green: no network/models)
uv run pytest tests/test_cli.py::test_notes_datasets_registered   # single test
uv run pytest tests/test_pipeline.py -k rrf                     # by keyword

uv run retrieve-bench compare --dataset scifact --retrievers bm25,dense,hybrid   # the headline CLI surface
uv run evaluations/striking_number/striking_number.py                            # reproduce the "striking number"
```

CI (`.github/workflows/ci.yml`) runs exactly `ruff check`, `mypy src tests`, `pytest`. There is no pytest config and no `conftest.py`.

## Architecture

### The `Retriever` protocol is the contract — everything hangs off it

`src/retrieve_bench/retrievers/base.py` defines the whole system's seam:

```python
@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float

@runtime_checkable
class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Hit]: ...
```

BM25, Dense, ColBERT, SIRA, **and `Pipeline`** all implement `search`. To add a retriever you implement one method and every downstream function works unchanged. **Never add a new method to the protocol lightly** — downstream code depends on `search` being the only interface.

### Retrievers take `Mapping[str, str]`, not `Corpus`

This deferred coupling is load-bearing and easy to miss. Concrete retrievers are structurally typed against `{doc_id: text}`, **not** `retrieve_bench.data.Corpus`. The adapter that resolves the two is `_corpus_to_texts(corpus)` in `cli.py` (flattens `Doc(title, text)` → `"{title} {text}"`). When using the library directly you build this mapping yourself; the CLI does it for you.

### The three data containers are deliberately dumb

`data.py`: `Corpus` (`{doc_id: Doc(title, text)}`), `Queries` (`{qid: str}`), `Qrels` (`{qid: {doc_id: int_grade}}`). No mutation API, no validation. They compare by value (dataclass `__eq__`), so load→save→load round-trips assert equality. `Qrels.qrels` has exactly the shape `ir_measures`/`pytrec_eval` consume.

### `evaluate()` scores; `ir_measures` does all the math

`evaluate.py` is the single scoring entry point: run the retriever, build an ir_measures *run* (`{qid: {doc_id: score}}`), score against qrels. **No metric math is hand-rolled** — ties, graded relevance, and edge cases are ir_measures' job. Two subtleties:
- Retrieval depth `k` defaults to the **max `@N` cutoff** across requested metrics (cutoffless metrics like `RR`/`AP` contribute `_DEFAULT_K=100`), so one retriever pass satisfies the whole metric set.
- The returned dict is keyed by the **caller's spec string** (`"Recall@10"`, not ir_measures' canonical `"R@10"`).

### `Pipeline` is hybrid retrieval — and it satisfies `Retriever`, so hybrid needs no special case

`pipeline.py` fuses multiple retrievers' ranked lists via Reciprocal Rank Fusion (`rrf_fuse`, `rrf_k=60` default). Because `Pipeline.search` has the same signature, you `evaluate(pipeline, ...)` exactly like BM25. "Hybrid is the default, not the option" is the project's headline opinion. An optional `Reranker` protocol exists but has no concrete implementation in v0.1.

### `evaluate_with_ci` — bootstrap the *scoring*, not the *retrieval*

`bootstrap.py` is the signature feature (`value ± [ci_low, ci_high]`). The load-bearing optimisation: **the retriever runs once**; per-query scores are cached via `ir_measures.iter_calc`; each bootstrap iteration resamples the cached per-query value arrays and recomputes the mean. For `B=1000` this is ~1000× faster than calling `evaluate()` in a loop. Results are deterministic given a fixed `seed`. `results.py`'s `Results` renders these as the screenshot-ready `±` markdown table.

### IO layer & the dataset registry

`io.py` has three surfaces over one `_atomic_write_text` primitive (sibling tmp + `os.replace`; never leaves a partial target): **BEIR directory** (`load_beir`/`save_beir` — `corpus.jsonl` / `queries.jsonl` / `qrels/test.tsv`, 3-col), standalone **TREC qrels** (4-col), and generic **JSONL**. BEIR is the canonical interchange format.

`cli.py` has two registries — adding a bundled dataset or retriever is a one-line dict entry:
- `DATASETS`: name → zero-arg loader returning `(Corpus, Queries, Qrels)`. Bundled: `scifact` (downloads + caches under `$XDG_CACHE_HOME/retrieve-bench`), plus `notes-keyword`/`notes-paraphrase`/`notes-conceptual` (load from `RETRIEVE_BENCH_DATA`, default `data/datasets`).
- `RETRIEVERS`: name → constructor taking `{doc_id: text}`. `hybrid` is a factory composing BM25+Dense into a `Pipeline`.

**The CLI is not an extension surface.** It only knows the hardcoded registry names. To score a custom retriever or custom BEIR dir, use the Python API (see `docs/reusing-retrieve-bench.md`), not the CLI.

### LLM features (`llm.py`, `qrels.py`, `sira.py`)

`LLMClient` is a thin `httpx` client over an OpenAI-compatible chat endpoint (LM Studio default: `LMSTUDIO_BASE_URL` / `LMSTUDIO_MODEL` env vars). It has a **defensive JSON-parse pipeline that never raises mid-batch** (strips markdown fences → `json.loads` → regex extract), because a 500-call qrels run must not die at call 400. Two methods: `expand` (`{"keywords":[...]}`) and `generate_query` (`{"query":"..."}`).

- `generate-qrels` CLI + `qrels.generate_qrels()`: **document-driven** synthetic qrels — one query per doc, the doc is relevant *by construction* (`rel=1`, no judge needed). Three styles probe different retrieval regimes: `keyword`, `paraphrase`, `conceptual` (the last applies a Jaccard overlap filter with bounded regeneration so it can't leak the note's tokens). Resumable via an on-disk JSONL cache under `--cache-dir`.
- `SIRARetriever`: LLM-enriched BM25 (index-time doc enrichment + query-time expansion, filtered against corpus document-frequency stats, then a single weighted BM25 query). It caches the enriched corpus to disk keyed on a hash of `(doc_ids, model, prompt)`.

## Conventions

- **Always-green tests.** `tests/` never hits the network and never downloads models. End-to-end paths use a monkeypatched toy dataset + `BM25Retriever` (in-process, download-free). Note: `dense` (sentence-transformers MiniLM), `colbert` (pylate), and `sira` all need model downloads or a live LM Studio — they are **not** exercised in the always-green unit tests; their integration is verified manually. When adding tests, prefer the monkeypatched-toy-dataset pattern (see `tests/test_cli.py::_toy_dataset`).
- **mypy is strict.** Untyped/stubless third-party deps (`bm25s`, `pyarrow`, `ir_measures`) get **sanctioned per-module overrides in `pyproject.toml`**, not inline `# type: ignore`. Outputs of those libraries are coerced to native Python at the wrapper boundary. Follow this pattern for new untyped deps.
- **CLI flag assertions** in tests resolve flags from the Click parameter model (`typer.main.get_command`), not rendered `--help` text — Rich truncates option tokens to terminal width, making substring assertions flaky in CI.
- **`__init__.py` does not re-export.** `from retrieve_bench import evaluate` binds the *module*. Always use fully-qualified imports: `from retrieve_bench.evaluate import evaluate`.
- **Conventional commits with `RB-NNN` ticket refs** (e.g. `feat(retrievers): add SIRARetriever — LLM-enriched BM25 (RB-025)`). `RB-NNN` is the ticket id from the `.claude/tickets/` system (gitignored).
- **`data/` is a gitignored runtime cache** (downloaded datasets, notes corpora, qrels/SIRA caches) — never commit it. `.claude/` and `.worktrees/` are also gitignored. SciFact downloads automatically; `dense` downloads MiniLM on first use.
- **ESCI is broken upstream** (decommissioned S3 bucket, 404); SciFact is the working bundled dataset. Don't reach for ESCI as a default.
- **`evaluations/` holds example usages of the library** (e.g. `striking_number/`, `sira_vs_dense_smoke/`) — self-contained, reproducible scripts over real corpora. They are distinct from `tests/`, which verifies the library's own code. This is the directory for separate projects demonstrating retrieve-bench.
