"""Amazon ESCI (Shopping Queries Dataset) loader.

Loads a subset of the ESCI challenge dataset into
:class:`~retrieve_bench.data.Corpus`, :class:`~retrieve_bench.data.Queries`,
and :class:`~retrieve_bench.data.Qrels`, preserving the graded relevance
judgements (E/S/C/I → 3/2/1/0).

The loader is split into three layers:

* **Pure parser** (``_build_from_example_rows``) — no dependencies; assembles
  the data containers from row dicts. Always testable with fixture data.
* **Parquet reader** (``load_esci``) — lazily imports :mod:`pyarrow` to read a
  local ``.parquet`` file into row dicts, then delegates to the parser.
* **Downloader** (``download_esci`` / ``load_esci_subset``) — uses stdlib
  :mod:`urllib` to fetch the examples parquet and cache it under a user cache
  directory.

ESCI is the first public dataset supported and the dogfooding target for the
"striking number" (RB-015). The examples table carries ``query``,
``product_id``, ``product_title``, and ``esci_label`` — sufficient to build
all three containers without joining the separate products table.
"""

from __future__ import annotations

import os
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from retrieve_bench.data import Corpus, Doc, Qrels, Queries

# E/S/C/I graded relevance — the core mapping this loader exists to preserve.
# Exact = the product is an exact match for the query; Substitute = a
# substitute product; Complement = a complementary product; Irrelevant = no
# match. These map to 3/2/1/0 so that standard graded metrics (nDCG) treat
# higher grades as more relevant.
_GRADE_MAP: dict[str, int] = {
    "E": 3,
    "S": 2,
    "C": 1,
    "I": 0,
}

#: Historical download URL for the ESCI examples parquet (Amazon S3 mirror).
#: **This bucket is decommissioned** — Amazon S3 returns ``NoSuchBucket`` for
#: it on every environment. The HuggingFace mirrors
#: (``amazon-science/esci-data``, ``amazon/massive-shopping-queries-dataset``)
#: are auth-gated (HTTP 401). There is no no-auth drop-in default. Pass an
#: accessible URL via the ``url`` parameter of :func:`download_esci` /
#: :func:`load_esci_subset` (e.g. a local ``file://`` path or an authenticated
#: mirror). The constant is retained as a reference to the original source.
DEFAULT_ESCI_EXAMPLES_URL = (
    "https://esci.s3.us-west-2.amazonaws.com/shopping_queries_dataset/"
    "examples/shopping_queries_dataset_examples.parquet"
)

# ESCI examples parquet column names (Amazon Science schema).
_QUERY_COL = "query"
_PRODUCT_ID_COL = "product_id"
_PRODUCT_TITLE_COL = "product_title"
_LABEL_COL = "esci_label"


def esci_label_to_grade(label: str) -> int:
    """Map an ESCI label (``E``/``S``/``C``/``I``) to a numeric relevance grade.

    Raises :class:`KeyError` for unknown labels — fail loudly rather than
    silently mapping to 0 (which would mask a schema mismatch).
    """
    return _GRADE_MAP[label.strip().upper()]


def _coerce_str(value: Any) -> str:
    """Coerce a parquet cell value to ``str`` (handles ``None``)."""
    if value is None:
        return ""
    return str(value)


def _build_from_example_rows(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[Corpus, Queries, Qrels]:
    """Build ``(Corpus, Queries, Qrels)`` from parsed ESCI example rows.

    Each row is expected to carry ``query``, ``product_id``,
    ``product_title``, and ``esci_label`` columns. Stable string qids are
    assigned by enumerating unique queries in first-seen order. ``product_id``
    becomes the doc_id; ``product_title`` becomes ``Doc.title``. If a
    ``(query, product_id)`` pair appears more than once the last label wins.
    """
    query_to_qid: dict[str, str] = {}
    queries: dict[str, str] = {}
    docs: dict[str, Doc] = {}
    qrels: dict[str, dict[str, int]] = {}

    for row in rows:
        query = _coerce_str(row.get(_QUERY_COL))
        if not query:
            continue
        if query not in query_to_qid:
            qid = str(len(query_to_qid))
            query_to_qid[query] = qid
            queries[qid] = query

        qid = query_to_qid[query]
        doc_id = _coerce_str(row.get(_PRODUCT_ID_COL))
        if not doc_id:
            continue

        if doc_id not in docs:
            docs[doc_id] = Doc(
                title=_coerce_str(row.get(_PRODUCT_TITLE_COL)),
                text="",
            )

        grade = esci_label_to_grade(_coerce_str(row.get(_LABEL_COL)))
        qrels.setdefault(qid, {})[doc_id] = grade

    return Corpus(docs=docs), Queries(queries=queries), Qrels(qrels=qrels)


def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    """Read a parquet file into a list of row dicts via :mod:`pyarrow`.

    ``pyarrow`` is imported lazily so this module is importable without it
    (e.g. for the grade-mapping tests); it is declared as a project dependency
    so it is always installed in the venv.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    return cast(list[dict[str, Any]], table.to_pylist())


def load_esci(
    path: Path | str,
    *,
    max_examples: int | None = None,
) -> tuple[Corpus, Queries, Qrels]:
    """Load an ESCI examples parquet file into ``(Corpus, Queries, Qrels)``.

    Parameters
    ----------
    path:
        Path to a local ``.parquet`` file in the ESCI examples schema.
    max_examples:
        If given, only the first ``max_examples`` rows are parsed (subset).
    """
    rows = _read_parquet_rows(Path(path))
    if max_examples is not None:
        rows = rows[:max_examples]
    return _build_from_example_rows(rows)


def _default_cache_dir() -> Path:
    """Return the default cache directory for downloaded datasets."""
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "retrieve-bench"
    return Path.home() / ".cache" / "retrieve-bench"


def download_esci(
    url: str = DEFAULT_ESCI_EXAMPLES_URL,
    cache_dir: Path | str | None = None,
) -> Path:
    """Download the ESCI examples parquet and cache it locally.

    If the file already exists in the cache it is returned without
    re-downloading. The download is atomic: the file is written to a sibling
    temp file first, then :func:`os.replace`d into place.

    Returns the path to the cached parquet file.
    """
    cache = Path(cache_dir) if cache_dir else _default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / Path(url).name

    if dest.exists():
        return dest

    tmp = cache / f".{dest.name}.{os.getpid()}.tmp"
    try:
        with (
            urllib.request.urlopen(url, timeout=60) as resp,
            tmp.open("wb") as fh,
        ):
            fh.write(resp.read())
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        msg = f"Failed to download ESCI parquet from {url!r}: {exc}."
        if url == DEFAULT_ESCI_EXAMPLES_URL:
            msg += (
                " The default URL points to a decommissioned Amazon S3"
                " bucket (NoSuchBucket); pass an accessible URL via the"
                " `url` parameter."
            )
        raise OSError(msg) from exc
    os.replace(tmp, dest)
    return dest


def load_esci_subset(
    *,
    cache_dir: Path | str | None = None,
    max_examples: int = 1000,
    url: str = DEFAULT_ESCI_EXAMPLES_URL,
) -> tuple[Corpus, Queries, Qrels]:
    """Download (if needed) and load a subset of the ESCI dataset.

    Combines :func:`download_esci` (fetch + cache) and :func:`load_esci`
    (parse + subset) into one call. The first invocation downloads the
    parquet; subsequent invocations hit the cache.

    Parameters
    ----------
    cache_dir:
        Where to cache the downloaded parquet. Defaults to
        ``$XDG_CACHE_HOME/retrieve-bench`` or ``~/.cache/retrieve-bench``.
    max_examples:
        Number of example rows to parse (default 1000 — a manageable subset).
    url:
        Download URL for the examples parquet.
    """
    path = download_esci(url=url, cache_dir=cache_dir)
    return load_esci(path, max_examples=max_examples)
