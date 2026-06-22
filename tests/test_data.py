"""Tests for the core data classes (RB-004, T1)."""

from retrieve_bench.data import Corpus, Doc, Qrels, Queries


def test_doc_is_value_equal() -> None:
    """Two Docs with the same fields compare equal; differing text breaks it."""
    assert Doc(title="t", text="a") == Doc(title="t", text="a")
    assert Doc(title="t", text="a") != Doc(title="t", text="b")


def test_corpus_value_equality_is_nested() -> None:
    """Corpus compares by its docs dict, including nested Doc values."""
    a = Corpus(docs={"d1": Doc(title="T", text="x"), "d2": Doc(title="", text="y")})
    b = Corpus(docs={"d2": Doc(title="", text="y"), "d1": Doc(title="T", text="x")})
    c = Corpus(docs={"d1": Doc(title="T", text="DIFFERENT"), "d2": Doc(title="", text="y")})
    assert a == b
    assert a != c


def test_queries_value_equality() -> None:
    """Queries compares by its str-valued dict."""
    assert Queries(queries={"q1": "alpha", "q2": "beta"}) == Queries(
        queries={"q2": "beta", "q1": "alpha"}
    )
    assert Queries(queries={"q1": "alpha"}) != Queries(queries={"q1": "ALPHA"})


def test_qrels_value_equality_and_int_grades() -> None:
    """Qrels compares by its nested dict; grades are int-valued."""
    a = Qrels(qrels={"q1": {"d1": 3, "d2": 0}, "q2": {"d3": 1}})
    b = Qrels(qrels={"q2": {"d3": 1}, "q1": {"d2": 0, "d1": 3}})
    assert a == b
    assert a != Qrels(qrels={"q1": {"d1": 3}})
    # grades are ints, not strings
    assert isinstance(a.qrels["q1"]["d1"], int)
