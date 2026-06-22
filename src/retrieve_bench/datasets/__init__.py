"""Dataset loaders for retrieve-bench.

Supports ESCI (Amazon Shopping Queries Dataset) and SciFact (BEIR format).
Additional loaders may be added in future tickets.
"""

from __future__ import annotations

from retrieve_bench.datasets.esci import (
    DEFAULT_ESCI_EXAMPLES_URL,
    download_esci,
    esci_label_to_grade,
    load_esci,
    load_esci_subset,
)
from retrieve_bench.datasets.scifact import (
    DEFAULT_SCIFACT_URL,
    download_scifact,
    load_scifact,
)

__all__ = [
    "DEFAULT_ESCI_EXAMPLES_URL",
    "DEFAULT_SCIFACT_URL",
    "download_esci",
    "download_scifact",
    "esci_label_to_grade",
    "load_esci",
    "load_esci_subset",
    "load_scifact",
]
