"""Shared cache-directory helper for dataset loaders.

Both the ESCI loader (``esci.py``) and the SciFact loader (``scifact.py``) cache
downloaded data under the same user cache directory. This module owns the
convention so both stay in sync.
"""

from __future__ import annotations

import os
from pathlib import Path


def _default_cache_dir() -> Path:
    """Return the default cache directory for downloaded datasets.

    Follows the XDG convention: ``$XDG_CACHE_HOME/retrieve-bench`` if set,
    otherwise ``~/.cache/retrieve-bench``.
    """
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "retrieve-bench"
    return Path.home() / ".cache" / "retrieve-bench"
