"""Dataset loaders for retrieve-bench.

Currently supports ESCI (Amazon Shopping Queries Dataset). Additional loaders
(BEIR-style datasets, custom corpora) may be added in future tickets.
"""

from __future__ import annotations

from retrieve_bench.datasets.esci import (
    DEFAULT_ESCI_EXAMPLES_URL,
    download_esci,
    esci_label_to_grade,
    load_esci,
    load_esci_subset,
)

__all__ = [
    "DEFAULT_ESCI_EXAMPLES_URL",
    "download_esci",
    "esci_label_to_grade",
    "load_esci",
    "load_esci_subset",
]
