"""Tests for the notes corpus loader (frontmatter'd markdown → Corpus).

Self-contained: writes toy fixtures to ``tmp_path`` (one over-length excluded,
one missing ``id`` skipped, one clean included). No network, no real ``data/``
dependency.
"""

from __future__ import annotations

from pathlib import Path

from retrieve_bench.data import Corpus, Doc, Qrels, Queries
from retrieve_bench.datasets.notes import load_notes
from retrieve_bench.io import load_beir, save_beir


def _write_note(
    path: Path,
    *,
    note_id: str | None,
    title: str,
    tags: list[str],
    body: str,
) -> None:
    """Write a toy markdown note with YAML frontmatter."""
    fm_lines = ["---"]
    if note_id is not None:
        fm_lines.append(f"id: {note_id}")
    fm_lines.append(f"title: {title}")
    fm_lines.append("tags:")
    for tag in tags:
        fm_lines.append(f"  - {tag}")
    fm_lines.append("---")
    fm_lines.append("")
    fm_lines.append(f"# {title}")
    path.write_text("\n".join(fm_lines) + "\n" + body, encoding="utf-8")


_CLEAN_BODY = (
    "This is the prose body of the clean note. "
    "It discusses concepts without using its own tags."
)

_LONG_BODY = " ".join(f"word{i}" for i in range(300))  # 300 words > 256


def _write_fixture(base: Path) -> None:
    """Write a 3-note fixture: clean, missing-id, over-length."""
    # Clean note (included) — has Connections section that must be stripped
    _write_note(
        base / "clean.md",
        note_id="20260210120900",
        title="System boundaries are chosen",
        tags=["systems-thinking", "epistemology"],
        body=(
            _CLEAN_BODY
            + "\n\n## Connections\n- [[link|Link]] — should be stripped\n"
        ),
    )
    # Missing id (skipped)
    _write_note(
        base / "noid.md",
        note_id=None,
        title="No ID note",
        tags=["misc"],
        body="This note has no id and should be skipped.",
    )
    # Over-length (excluded)
    _write_note(
        base / "long.md",
        note_id="20260101000000",
        title="Overly long note",
        tags=["misc"],
        body=_LONG_BODY,
    )


# ---------------------------------------------------------------------------
# Core: filtering, keying, section stripping
# ---------------------------------------------------------------------------


def test_load_notes_filters_and_keys(tmp_path: Path) -> None:
    """Only the clean note survives; it's keyed by its frontmatter id."""
    _write_fixture(tmp_path)
    corpus = load_notes(tmp_path, max_words=256)

    assert set(corpus.docs.keys()) == {"20260210120900"}
    doc = corpus.docs["20260210120900"]
    assert isinstance(doc, Doc)
    assert doc.title == "System boundaries are chosen"
    # Title H1 + prose body retained
    assert "System boundaries are chosen" in doc.text
    assert "prose body of the clean note" in doc.text


def test_load_notes_strips_connections_section(tmp_path: Path) -> None:
    """## Connections section and everything below it is stripped."""
    _write_fixture(tmp_path)
    corpus = load_notes(tmp_path, max_words=256)
    doc = corpus.docs["20260210120900"]

    assert "[[link" not in doc.text
    assert "should be stripped" not in doc.text


def test_load_notes_strips_all_three_sections(tmp_path: Path) -> None:
    """All three strip headings (Connections, INBOX, Source) are truncated."""
    base = tmp_path / "notes"
    base.mkdir()
    _write_note(
        base / "multi.md",
        note_id="20260301000000",
        title="Multi section note",
        tags=["test"],
        body=(
            "Prose before sections.\n\n"
            "## Source\n- cf. Book (1982)\n\n"
            "## Connections\n- [[link]]\n\n"
            "## INBOX\n- inbox item\n"
        ),
    )
    corpus = load_notes(base, max_words=256)
    doc = corpus.docs["20260301000000"]

    assert "Prose before sections." in doc.text
    # Everything from the first strip heading onward is gone
    assert "cf. Book" not in doc.text
    assert "[[link]]" not in doc.text
    assert "inbox item" not in doc.text


def test_load_notes_excludes_tags(tmp_path: Path) -> None:
    """Tags are absent from the indexable text (they're in frontmatter only)."""
    _write_fixture(tmp_path)
    corpus = load_notes(tmp_path, max_words=256)
    doc = corpus.docs["20260210120900"]

    assert "systems-thinking" not in doc.text
    assert "epistemology" not in doc.text


def test_load_notes_retains_title_and_prose(tmp_path: Path) -> None:
    """The H1 title and prose body above strip sections are retained."""
    _write_fixture(tmp_path)
    corpus = load_notes(tmp_path, max_words=256)
    doc = corpus.docs["20260210120900"]

    assert doc.title == "System boundaries are chosen"
    assert "# System boundaries are chosen" in doc.text
    assert "prose body of the clean note" in doc.text


# ---------------------------------------------------------------------------
# Edge cases: ordering, over-length, missing id, recursion
# ---------------------------------------------------------------------------


def test_load_notes_orders_by_id(tmp_path: Path) -> None:
    """Surviving notes are sorted by id for determinism."""
    base = tmp_path / "notes"
    base.mkdir()
    for nid, title in [
        ("20260301000000", "Third"),
        ("20260101000000", "First"),
        ("20260201000000", "Second"),
    ]:
        _write_note(
            base / f"{nid}.md",
            note_id=nid,
            title=title,
            tags=[],
            body=f"Body for {title}.",
        )
    corpus = load_notes(base, max_words=256)

    assert list(corpus.docs.keys()) == [
        "20260101000000",
        "20260201000000",
        "20260301000000",
    ]


def test_load_notes_over_length_excluded(tmp_path: Path) -> None:
    """Notes whose prose exceeds max_words are excluded."""
    _write_fixture(tmp_path)
    corpus = load_notes(tmp_path, max_words=256)
    assert "20260101000000" not in corpus.docs


def test_load_notes_missing_id_skipped(tmp_path: Path) -> None:
    """Notes without an id field are skipped."""
    _write_fixture(tmp_path)
    corpus = load_notes(tmp_path, max_words=256)
    assert len(corpus.docs) == 1


def test_load_notes_recursive(tmp_path: Path) -> None:
    """Notes in subdirectories are found via rglob."""
    sub = tmp_path / "subdir" / "deep"
    sub.mkdir(parents=True)
    _write_note(
        sub / "nested.md",
        note_id="20260401000000",
        title="Nested note",
        tags=[],
        body="Nested prose.",
    )
    corpus = load_notes(tmp_path, max_words=256)
    assert "20260401000000" in corpus.docs


# ---------------------------------------------------------------------------
# Round-trip through BEIR format
# ---------------------------------------------------------------------------


def test_load_notes_roundtrips_beir(tmp_path: Path) -> None:
    """Corpus saves via save_beir and reloads via load_beir with equal content."""
    _write_fixture(tmp_path)
    corpus = load_notes(tmp_path, max_words=256)

    out = tmp_path / "beir_out"
    save_beir(out, corpus, Queries(queries={}), Qrels(qrels={}))

    loaded_corpus, _, _ = load_beir(out)
    assert loaded_corpus == corpus


# ---------------------------------------------------------------------------
# Empty / no-notes edge case
# ---------------------------------------------------------------------------


def test_load_notes_empty_dir(tmp_path: Path) -> None:
    """An empty directory yields an empty Corpus."""
    corpus = load_notes(tmp_path, max_words=256)
    assert isinstance(corpus, Corpus)
    assert len(corpus.docs) == 0
