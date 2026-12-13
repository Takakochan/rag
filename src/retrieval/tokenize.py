import re

from src.model import ChunkKind

_CAMEL_BOUNDARY = re.compile(
    r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
)


def tokenize_plain(text: str) -> list[str]:
    """Whole-word tokens, the way a natural-language question uses them."""
    return [w.lower() for w in re.findall(r"\w+", text)]


def tokenize_split(text: str) -> list[str]:
    """Identifier-aware tokens: split snake_case and camelCase.

    "fused_batched_moe" -> ["fused", "batched", "moe"].
    """
    tokens: list[str] = []
    for word in re.findall(r"\w+", text):
        for part in word.split("_"):
            if not part:
                continue
            tokens.extend(
                s.lower() for s in _CAMEL_BOUNDARY.sub(" ", part).split()
            )
    return tokens


def tokenize_chunk(text: str, file_path: str) -> list[str]:
    """Tokenize corpus text by chunk kind: identifier-split for code,
    plain words for docs."""
    if ChunkKind.from_path(file_path) is ChunkKind.CODE:
        return tokenize_split(text)
    return tokenize_plain(text)


def tokenize_query(text: str) -> list[str]:
    """Tokenize a question for retrieval.

    Whether the question is about docs or code is unknown ahead of
    retrieval, so this unions both tokenizations (deduplicated, so a
    word shared by both forms, e.g. "activation", is not double-counted
    in the BM25 score).
    """
    return list(dict.fromkeys(tokenize_plain(text) + tokenize_split(text)))
