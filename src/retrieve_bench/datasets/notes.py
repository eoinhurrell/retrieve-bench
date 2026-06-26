"""Notes corpus loader: frontmatter'd markdown → :class:`~retrieve_bench.data.Corpus`.

The SIRA-vs-dense bake-off (``docs/sira-vs-dense-notes-bakeoff.md``) evaluates
retrievers on a personal Zettelkasten — markdown files with YAML frontmatter
(``id``, ``title``, ``tags``). This loader ingests that folder into the
standard :class:`~retrieve_bench.data.Corpus` shape, applying the bake-off's
corpus-definition rules:

* **Whole-note indexing** (no chunking) — both retrieval arms adopt this for a
  fair comparison, so the dense arm's embedding-model context window is the
  binding constraint. A ``max_words`` filter excludes over-long notes *before*
  qrels generation, ensuring both arms evaluate on an identical corpus.
* **Section stripping** — the ``## Connections`` / ``## INBOX`` / ``## Source``
  sections are structural metadata (wikilinks, backlinks, source citations),
  not content a searcher queries for. They are dropped from the indexable text.
* **Tag exclusion** — tags live in the frontmatter and are excluded from the
  indexable text (they would trivially solve the conceptual qrels and
  contaminate the discriminative test). Because the entire frontmatter block
  is stripped, tags never enter the body prose.
* **Deterministic ordering** — surviving notes are sorted by ``id`` so corpus
  hashing (downstream cache keys) and qrels generation are reproducible.

Frontmatter parsing is stdlib-only (a line scan of the ``---``-delimited YAML
header). The notes use three known fields (``id``, ``title``, ``tags``); a full
``pyyaml`` dependency is unwarranted. Notes missing ``id`` are skipped + logged
(the ``id`` is the document key; fabricating one would break the qrels link).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from retrieve_bench.data import Corpus, Doc

_logger = logging.getLogger(__name__)

#: Headings whose sections (and everything below them) are stripped from the
#: indexable text. These are structural metadata, not queryable content.
_STRIP_HEADINGS: tuple[str, ...] = ("Connections", "INBOX", "Source")

#: Regex matching a ``## Heading`` line whose heading name is in
#: :data:`_STRIP_HEADINGS`. Anchored at line start (MULTILINE); the heading
#: text must be one of the strip names (case-sensitive — matching the
#: Zettelkasten convention).
_STRIP_HEADING_RE = re.compile(
    r"^##\s+(" + "|".join(_STRIP_HEADINGS) + r")\b",
    re.MULTILINE,
)

#: Default word-count threshold. Notes whose body prose exceeds this are
#: excluded (the dense arm embeds whole notes; over-long notes exceed a
#: 512-token MiniLM-class window). ~170 of 423 notes survive at 256 words.
_DEFAULT_MAX_WORDS = 256


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Split a markdown file into its YAML frontmatter fields and body.

    Returns ``(fields, body)`` where ``fields`` maps known scalar keys
    (``id``, ``title``) to their string values, and ``body`` is the markdown
    after the closing ``---`` delimiter. If no frontmatter is present,
    ``fields`` is empty and ``body`` is the original text.

    Only scalar ``key: value`` lines are parsed. List-valued keys (e.g.
    ``tags``) are ignored — tags are excluded from indexable text by virtue of
    the entire frontmatter block being stripped, so they are never needed.
    """
    if not text.startswith("---"):
        return {}, text

    lines = text.splitlines(keepends=True)
    # lines[0] is the opening "---"; find the closing "---" on its own line.
    close_idx: int | None = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            close_idx = i
            break

    if close_idx is None:
        # Unclosed frontmatter — treat the whole file as body.
        return {}, text

    fm_lines = lines[1:close_idx]
    body = "".join(lines[close_idx + 1 :])

    fields: dict[str, str] = {}
    for line in fm_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("-"):
            continue
        if ":" not in stripped:
            continue
        key, _, value = stripped.partition(":")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key in ("id", "title"):
            fields[key] = value

    return fields, body


def _strip_metadata_sections(body: str) -> str:
    """Drop everything from the first strip-heading onward.

    The ``## Connections`` / ``## INBOX`` / ``## Source`` sections and all
    content below them are structural metadata, not queryable prose.
    """
    match = _STRIP_HEADING_RE.search(body)
    if match is not None:
        return body[: match.start()].rstrip()
    return body.rstrip()


def load_notes(
    notes_dir: Path | str,
    *,
    max_words: int = _DEFAULT_MAX_WORDS,
) -> Corpus:
    """Load a folder of frontmatter'd markdown notes into a :class:`Corpus`.

    Walks ``*.md`` recursively, parses YAML frontmatter (``id``, ``title``)
    with stdlib only, extracts the title + body prose, strips the
    ``## Connections`` / ``## INBOX`` / ``## Source`` sections, excludes tags
    (they live in the frontmatter, which is stripped entirely), enforces the
    word-count filter on the remaining prose, skips + logs notes missing
    ``id``, sorts surviving notes by ``id`` for determinism, and returns a
    :class:`Corpus` keyed by the frontmatter ``id``.

    Parameters
    ----------
    notes_dir:
        Directory containing ``*.md`` note files (searched recursively).
    max_words:
        Maximum word count for the body prose (the text after frontmatter and
        section stripping, including the ``# H1`` title line). Notes exceeding
        this are excluded (keyword-only; default 256).

    Returns
    -------
    Corpus
        Keyed by frontmatter ``id``, sorted by ``id`` for reproducibility.
    """
    base = Path(notes_dir)
    docs: dict[str, Doc] = {}

    for path in sorted(base.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        fields, body = _parse_frontmatter(text)

        note_id = fields.get("id")
        if not note_id:
            _logger.warning("Skipping %s: no 'id' field in frontmatter", path)
            continue

        title = fields.get("title", "")
        prose = _strip_metadata_sections(body)

        word_count = len(prose.split())
        if word_count > max_words:
            _logger.info(
                "Skipping %s (%s): %d words exceeds max_words=%d",
                path,
                note_id,
                word_count,
                max_words,
            )
            continue

        docs[note_id] = Doc(title=title, text=prose)

    # Deterministic ordering: sort by id so corpus hashing and qrels gen are
    # reproducible across runs.
    ordered = {doc_id: docs[doc_id] for doc_id in sorted(docs)}
    return Corpus(docs=ordered)
