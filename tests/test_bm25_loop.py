import pytest

from src.retreaval.bm25_formulas import idf
from src.retreaval.bm25_loop import (
    bm25_weights,
    count_terms,
    doc_lengths,
    document_frequency,
    search,
)

DOCS = [
    ["lora", "config"],
    ["lora", "lora", "adapter", "weight"],
    ["server", "config", "port", "host", "config", "timeout"],
    ["server", "config", "host", "port"],
]


def make_weights() -> list[dict[str, float]]:
    """Build BM25 weights for the hand-calculated example."""
    tfs = count_terms(DOCS)
    idf_values = idf(document_frequency(tfs), len(DOCS))
    return bm25_weights(tfs, doc_lengths(DOCS), idf_values)


def test_doc_lengths() -> None:
    assert doc_lengths(DOCS) == [2, 4, 6, 4]


def test_document_frequency() -> None:
    df = document_frequency(count_terms(DOCS))
    assert df["lora"] == 2
    assert df["config"] == 3
    assert df["adapter"] == 1


def test_idf() -> None:
    values = idf({"lora": 2, "config": 3, "adapter": 1}, 4)
    assert values["lora"] == pytest.approx(0.693, abs=1e-3)
    assert values["config"] == pytest.approx(0.357, abs=1e-3)
    assert values["adapter"] == pytest.approx(1.204, abs=1e-3)


def test_search_top2() -> None:
    result = search(["lora", "config"], make_weights(), k=2)
    assert [i for i, _ in result] == [0, 1]
    assert result[0][1] == pytest.approx(1.355, abs=1e-3)
    assert result[1][1] == pytest.approx(0.990, abs=1e-3)


def test_search_all_in_order() -> None:
    result = search(["lora", "config"], make_weights(), k=4)
    assert [i for i, _ in result] == [0, 1, 2, 3]


def test_search_query_order_does_not_matter() -> None:
    weights = make_weights()
    assert search(["lora", "config"], weights, k=2) == search(
        ["config", "lora"], weights, k=2
    )
