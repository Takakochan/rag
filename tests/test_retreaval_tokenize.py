from src.retreaval.tokenize import (
    tokenize_chunk,
    tokenize_plain,
    tokenize_query,
    tokenize_split,
)


def test_tokenize_plain_lowercases_and_splits_on_punctuation() -> None:
    assert tokenize_plain("Hello, World!") == ["hello", "world"]


def test_tokenize_split_breaks_snake_case() -> None:
    assert tokenize_split("fused_batched_moe") == ["fused", "batched", "moe"]


def test_tokenize_split_breaks_camel_case() -> None:
    assert tokenize_split("FusedMoEActivationFormat") == [
        "fused", "mo", "e", "activation", "format",
    ]


def test_tokenize_split_leaves_plain_words_unchanged() -> None:
    assert tokenize_split("activation formats") == ["activation", "formats"]


def test_tokenize_chunk_splits_identifiers_for_code_files() -> None:
    assert tokenize_chunk("fused_batched_moe", "data/raw/vllm/moe.py") == [
        "fused", "batched", "moe",
    ]


def test_tokenize_chunk_keeps_whole_words_for_doc_files() -> None:
    assert tokenize_chunk("fused_batched_moe", "data/raw/vllm/moe.md") == [
        "fused_batched_moe",
    ]


def test_tokenize_query_unions_both_forms_without_duplicates() -> None:
    tokens = tokenize_query("What does the fused_batched moe layer return?")
    assert "fused_batched" in tokens
    assert "fused" in tokens
    assert "moe" in tokens
    assert tokens.count("moe") == 1
