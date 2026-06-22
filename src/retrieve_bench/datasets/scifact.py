"""SciFact dataset loader (BEIR format).

Downloads the BEIR-format SciFact dataset, caches it locally, and returns
:class:`~retrieve_bench.data.Corpus`, :class:`~retrieve_bench.data.Queries`,
and :class:`~retrieve_bench.data.Qrels`. SciFact is standard BEIR layout
(``corpus.jsonl`` / ``queries.jsonl`` / ``qrels/test.tsv``, 3-col), so this
loader is **download + unzip + delegate to** :func:`~retrieve_bench.io.load_beir`
— it does not reimplement the BEIR parser (RB-004 owns that).

SciFact: 5,183 documents (scientific abstracts), 300 test queries (claims),
binary relevance (0/1). It is the concrete target for the MRR + Recall@k
milestone.

The loader is split into two layers:

* **Downloader** (``download_scifact``) — uses stdlib :mod:`urllib` to fetch the
  zip and :mod:`zipfile` to extract it. The extraction is atomic: the zip is
  extracted to a temp directory, then the ``scifact/`` subdir is renamed into
  place via :func:`os.replace` (atomic dir rename on POSIX). A second call
  returns the cached directory without re-downloading.
* **Loader** (``load_scifact``) — calls ``download_scifact`` then delegates to
  :func:`~retrieve_bench.io.load_beir`.
"""

from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

from retrieve_bench.data import Corpus, Qrels, Queries
from retrieve_bench.datasets._cache import _default_cache_dir
from retrieve_bench.io import load_beir

#: BEIR SciFact zip URL (TU Darmstadt mirror). ~5 MB; unzips to ``scifact/``
#: containing ``corpus.jsonl``, ``queries.jsonl``, and
#: ``qrels/{train,dev,test}.tsv``.
DEFAULT_SCIFACT_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/"
    "datasets/scifact.zip"
)

# The BEIR zip extracts to a top-level directory named after the dataset.
_DATASET_DIR_NAME = "scifact"


def download_scifact(
    url: str = DEFAULT_SCIFACT_URL,
    cache_dir: Path | str | None = None,
) -> Path:
    """Download the BEIR SciFact zip, extract it, and cache the extracted dir.

    If the extracted directory already exists in the cache (with
    ``corpus.jsonl`` present) it is returned without re-downloading. The
    download is atomic (sibling tmp + :func:`os.replace`); the extraction is
    atomic (temp dir + dir-rename).

    Returns the path to the extracted ``scifact/`` directory — the BEIR dir
    that :func:`~retrieve_bench.io.load_beir` reads.
    """
    cache = Path(cache_dir) if cache_dir else _default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    dataset_dir = cache / _DATASET_DIR_NAME

    # Cache hit: extracted dir with corpus.jsonl present
    if (dataset_dir / "corpus.jsonl").exists():
        return dataset_dir

    # Stale or incomplete extraction: remove before re-downloading
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    # Download zip atomically (sibling tmp + os.replace, as in RB-012)
    zip_path = cache / f"{_DATASET_DIR_NAME}.zip"
    if not zip_path.exists():
        tmp = cache / f".{_DATASET_DIR_NAME}.zip.{os.getpid()}.tmp"
        try:
            with (
                urllib.request.urlopen(url, timeout=60) as resp,
                tmp.open("wb") as fh,
            ):
                fh.write(resp.read())
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            msg = f"Failed to download SciFact zip from {url!r}: {exc}."
            if url == DEFAULT_SCIFACT_URL:
                msg += (
                    " Pass an accessible URL via the `url` parameter"
                    " (e.g. a local `file://` path to a SciFact zip)."
                )
            raise OSError(msg) from exc
        os.replace(tmp, zip_path)

    # Extract atomically: extract to temp dir, then rename the dataset subdir
    extract_tmp = cache / f".{_DATASET_DIR_NAME}.{os.getpid()}"
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_tmp)
        extracted = extract_tmp / _DATASET_DIR_NAME
        if not extracted.exists():
            raise OSError(
                f"SciFact zip from {url!r} did not contain a top-level"
                f" '{_DATASET_DIR_NAME}/' directory."
            )
        os.replace(extracted, dataset_dir)
    finally:
        if extract_tmp.exists():
            shutil.rmtree(extract_tmp, ignore_errors=True)

    return dataset_dir


def load_scifact(
    cache_dir: Path | str | None = None,
    url: str = DEFAULT_SCIFACT_URL,
) -> tuple[Corpus, Queries, Qrels]:
    """Download (if needed) and load the SciFact dataset.

    Combines :func:`download_scifact` (fetch + extract + cache) and
    :func:`~retrieve_bench.io.load_beir` (parse BEIR dir) into one call. The
    first invocation downloads and extracts; subsequent invocations hit the
    cache.

    Parameters
    ----------
    cache_dir:
        Where to cache the extracted dataset. Defaults to
        ``$XDG_CACHE_HOME/retrieve-bench`` or ``~/.cache/retrieve-bench``.
    url:
        Download URL for the SciFact zip.
    """
    dataset_dir = download_scifact(url=url, cache_dir=cache_dir)
    return load_beir(dataset_dir)
