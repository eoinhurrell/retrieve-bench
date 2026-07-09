# Reusing retrieve-bench from another uv project

retrieve-bench lives on GitHub, not PyPI. This doc is for the **other** project —
the one that has its *own* retriever (a vector store, a RAG pipeline, a custom
ranker) and wants retrieve-bench's IR metrics, bootstrapped 95% CIs, and
screenshot-ready comparison tables scored over its *own* corpus and queries.

The short version: depend on the git repo, wrap your retriever in one method,
hand over a corpus + queries + qrels, and call `evaluate_with_ci`. Everything
below unpacks that.

## Prerequisites

- Your project must target **Python ≥ 3.13** (`retrieve-bench` pins
  `requires-python >= 3.13`). This is a hard requirement.
- [uv](https://docs.astral.sh/uv/) installed.
- The repo currently ships **no `LICENSE`**. Default copyright is "all rights
  reserved," which technically bars redistribution — if you intend to depend on
  this in earnest, ask the maintainer to add one first.

## Install as a git dependency

`uv add` writes the correct config for whatever uv you have installed, so lead
with it. The package name is `retrieve-bench`; the import name is `retrieve_bench`.

```bash
# default branch HEAD — simplest, public repo
uv add "retrieve-bench @ git+https://github.com/eoinhurrell/retrieve-bench.git"

# pin for reproducibility (recommended for anything shared or in CI)
uv add "retrieve-bench @ git+https://github.com/eoinhurrell/retrieve-bench.git" --rev <commit-sha>
uv add "retrieve-bench @ git+https://github.com/eoinhurrell/retrieve-bench.git" --tag v0.1.0
uv add "retrieve-bench @ git+https://github.com/eoinhurrell/retrieve-bench.git" --branch main
```

Modern uv splits the dependency *name* (in `[project]`) from its *source* (in
`[tool.uv.sources]`). A pinned add produces roughly:

```toml
[project]
dependencies = ["retrieve-bench"]

[tool.uv.sources]
retrieve-bench = { git = "https://github.com/eoinhurrell/retrieve-bench.git", rev = "<commit-sha>" }
```

### Private repo (SSH)

If the repo is private, use SSH — the consuming machine needs an SSH key or a
deploy token with read access:

```bash
uv add "retrieve-bench @ git+ssh://git@github.com/eoinhurrell/retrieve-bench.git"
# → [tool.uv.sources] retrieve-bench = { git = "ssh://git@github.com/eoinhurrell/retrieve-bench.git" }
```

For CI without SSH keys, use HTTPS with a PAT exposed via `git`'s credential
helper or the `GIT_ASKPASS` trick; uv honours standard git auth.

### Editable co-development

If you're hacking on retrieve-bench alongside the consuming project (clones side
by side), install it editable so changes are picked up without reinstalling:

```bash
uv add --editable ../retrieve-bench
```

## Verify the install

```bash
uv run retrieve-bench --help
uv run python -c "from retrieve_bench.evaluate import evaluate; print('ok')"
uv run retrieve-bench compare --dataset scifact --retrievers bm25,dense,hybrid
```

First `compare` downloads SciFact (~5 MB, cached under
`$XDG_CACHE_HOME/retrieve-bench`); the dense retriever downloads a MiniLM model
on first use.

> **Import gotcha.** `retrieve_bench/__init__.py` only sets `__version__` — it
> does **not** re-export the public API. So `from retrieve_bench import evaluate`
> binds the *module*, not the function, and `evaluate(...)` then raises
> `TypeError: 'module' object is not callable`. Always import from the
> submodule: `from retrieve_bench.evaluate import evaluate`. (Some in-repo
> docstrings show the shorthand; they're aspirational. The README uses the
> fully-qualified form, and so does this doc.)

## Benchmark *your* retriever

This is the main event. The entire library is built on one structural contract
(`src/retrieve_bench/retrievers/base.py`):

```python
@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float

@runtime_checkable
class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Hit]: ...
```

Any object with a `search(query, k) -> list[Hit]` method is a `Retriever`. You
don't subclass anything or register anywhere — just wrap your project's search
and every downstream function (`evaluate`, `evaluate_with_ci`, `Pipeline`) works
unchanged.

A complete, runnable benchmark of your retriever against a BM25 baseline:

```python
# bench_my_retriever.py — lives in YOUR project
from retrieve_bench.data import Corpus, Queries, Qrels
from retrieve_bench.io import load_beir
from retrieve_bench.retrievers.base import Hit
from retrieve_bench.retrievers.bm25 import BM25Retriever       # lexical baseline
from retrieve_bench.bootstrap import evaluate_with_ci
from retrieve_bench.results import Results

# 1) Adapt YOUR retriever to the protocol. Works for a vector store, a RAG
#    retriever, a custom ranker — anything with a top-k search.
class MyRetriever:
    def __init__(self, index):
        self._index = index

    def search(self, query: str, k: int) -> list[Hit]:
        raw = self._index.search(query, top_k=k)            # your project's API
        return [Hit(doc_id=str(r.id), score=float(r.score)) for r in raw]

# 2) Bring a corpus + queries + qrels (BEIR layout here — see "Bringing your
#    own data" below for the other shapes).
corpus, queries, qrels = load_beir("data/my-beir-dataset")

# 3) Build retrievers over the corpus texts. Corpus.docs is {doc_id: Doc(title, text)};
#    retrievers take a flat {doc_id: text} mapping.
texts = {doc_id: f"{d.title} {d.text}".strip() for doc_id, d in corpus.docs.items()}
mine = MyRetriever(build_index(texts))     # your project
bm25 = BM25Retriever(texts)                # baseline

metrics = ["RR", "Recall@10", "Recall@100", "nDCG@10"]

# 4) Score with bootstrapped 95% CIs, render the ± table.
results = Results()
results.add("MyProject", evaluate_with_ci(mine, queries, qrels, metrics, n_bootstrap=1000, seed=42))
results.add("BM25",      evaluate_with_ci(bm25, queries, qrels, metrics, n_bootstrap=1000, seed=42))
print(results.to_markdown())
```

This prints a `value ± half_width` table — the signature retrieve-bench look,
visibly different from a bare BEIR table. `evaluate_with_ci` runs retrieval
**once** and bootstraps over cached per-query scores, so `n_bootstrap=1000` is
not 1000× the cost of a single eval.

### Variations

- **Point estimates only** (no CIs): swap `evaluate_with_ci` for
  `retrieve_bench.evaluate.evaluate(...)` → returns `dict[str, float]`.
- **Hybrid of your retriever + BM25** via Reciprocal Rank Fusion:
  ```python
  from retrieve_bench.pipeline import Pipeline
  hybrid = Pipeline([mine, bm25])          # implements Retriever too
  results.add("Hybrid", evaluate_with_ci(hybrid, queries, qrels, metrics, n_bootstrap=1000, seed=42))
  ```
- **More retrievers in one table**: keep calling `results.add(name, ...)` —
  `Results` columns follow the first pipeline's metric order.

## Bringing your own data

You need three things: a `Corpus` (`{doc_id: Doc(title, text)}`), a `Queries`
(`{qid: text}`), and a `Qrels` (`{qid: {doc_id: grade}}`). Four ways to get them:

### 1. BEIR directory (recommended for a reusable eval set)

`load_beir(directory)` reads a standard BEIR layout (`src/retrieve_bench/io.py`):

```
my-beir-dataset/
  corpus.jsonl     {"_id": doc_id, "title": str, "text": str}
  queries.jsonl    {"_id": qid,    "text": str}
  qrels/test.tsv   qid \t doc_id \t score     (3-col; header row optional)
```

```python
from retrieve_bench.io import load_beir, save_beir
corpus, queries, qrels = load_beir("data/my-beir-dataset")
```

`save_beir(directory, corpus, queries, qrels)` writes the same shape — build your
eval set once, persist it, reuse it across runs. Writes are atomic (temp file +
`os.replace`), so an interrupted write never leaves a partial target.

### 2. TREC qrels + in-memory corpus/queries

If you already have a 4-col TREC qrels file (`qid \t 0 \t doc_id \t rel`) and
build the corpus/queries from your project's objects:

```python
from retrieve_bench.data import Corpus, Doc, Queries, Qrels
from retrieve_bench.io import load_trec_qrels

qrels = load_trec_qrels("data/qrels.test")           # 4-col TREC
corpus = Corpus(docs={d_id: Doc(title=t, text=x) for d_id, (t, x) in your_docs})
queries = Queries(queries=your_queries)              # {qid: text}
```

### 3. Generate qrels from your own docs (no judgements yet)

If you have a folder of documents but no query/relevance set, retrieve-bench can
generate one: one query per document, and the document is relevant *by
construction* (`rel=1`). Point `generate-qrels` at a folder of frontmatter'd
markdown notes (YAML `id`/`title`/`tags`):

```bash
uv run retrieve-bench generate-qrels --notes-dir ./my-docs --style paraphrase \
    --out data/my-beir-dataset --max-words 256 --seed 42
```

This writes a BEIR directory you can then load with `load_beir` (path 1). Three
styles probe different retrieval regimes — `keyword`, `paraphrase`,
`conceptual`. Or call it programmatically:

```python
from retrieve_bench.datasets.notes import load_notes
from retrieve_bench.llm import LLMClient
from retrieve_bench.qrels import generate_qrels

corpus = load_notes("./my-docs", max_words=256)
result = generate_qrels(corpus, LLMClient(), style="paraphrase", seed=42)
# result.queries, result.qrels, result.n_generated, result.n_skipped
```

This needs an OpenAI-compatible chat endpoint (LM Studio by default), configured
via env vars:

```bash
export LMSTUDIO_BASE_URL=http://localhost:1234/v1   # default
export LMSTUDIO_MODEL=qwen3-14b                     # any model you've loaded
```

Generation is **resumable**: each `(qid, query, doc_id)` triple is appended to a
JSONL cache as it's produced, so a crash mid-corpus loses nothing.

### 4. Tiny in-memory set (smoke test)

For a 15-line sanity check with no external data, construct the objects directly
— see the README's "15-line example".

> **The CLI is not your extension surface.** `retrieve-bench compare`/`evaluate`
> only know the hardcoded dataset names (`scifact`, `notes-keyword`,
> `notes-paraphrase`, `notes-conceptual` — the `DATASETS` dict in
> `src/retrieve_bench/cli.py`) and the bundled retrievers. To score against
> *your* BEIR directory or *your* retriever, use the Python API above. The CLI
> is for the bundled SciFact/notes bake-offs; the library is for everything else.

## Metrics

Pass any [`ir_measures`](https://ir-measures.org/) spec string. Common ones:

| Spec | Meaning |
|---|---|
| `RR` | Reciprocal Rank (a.k.a. MRR) |
| `nDCG@k` | Normalized DCG at cutoff k |
| `Recall@k` | Recall at cutoff k |
| `P@k` | Precision at cutoff k |
| `AP` | Average Precision (MAP when averaged) |

Default metric set (what the CLI uses unless you pass `--metrics`):
`RR,Recall@10,Recall@25,Recall@50,Recall@75,Recall@100`. Retrieval depth `k`
defaults to the max `@N` cutoff across your requested metrics, so one retriever
pass satisfies all of them.

## Reproducibility & updates

- **Pin a commit or tag** (see Install). The API is `0.1.0` and will move — don't
  float on `main` for shared or CI work. For a stable named pin, the maintainer
  can publish a tag (`git tag v0.1.0 && git push --tags`) and you consume with
  `--tag v0.1.0`.
- **Update** to the latest of your pinned source:
  ```bash
  uv lock --upgrade-package retrieve-bench
  ```
- **CIs are deterministic** given `seed`. Retrieval runs once; each bootstrap
  iteration resamples cached per-query value arrays and recomputes the mean.

## Caveats

- **Python ≥ 3.13** is a hard requirement on the consuming project.
- **No `LICENSE`** in the repo yet — resolve that before depending on it in earnest.
- **Heavy first install**: `sentence-transformers` / `pylate` pull in torch. First
  `uv sync` is large; make sure platform wheels resolve for your target.
- **`__init__.py` doesn't re-export** — use fully-qualified imports
  (`from retrieve_bench.evaluate import evaluate`).
- **CLI registries are hardcoded**, not pluggable — custom retrievers/datasets go
  through the Python API, not the CLI.
- **LLM features only** — `generate-qrels` and the `sira` retriever need
  `LMSTUDIO_BASE_URL` / `LMSTUDIO_MODEL`. Plain `evaluate` / `compare` over a
  BEIR dataset need no LLM.
