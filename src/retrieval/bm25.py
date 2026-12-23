import json
from functools import lru_cache
from pathlib import Path

from src.model import Chunk
from src.retrieval.bm25_formulas import idf
from src.retrieval.bm25_loop import (
    bm25_weights,
    count_terms,
    doc_lengths,
    document_frequency,
)
from src.retrieval.bm25_loop import search as _search_weights
from src.retrieval.tokenize import tokenize_chunk, tokenize_query
from src.chunker import chunk_text

_SOURCES_FILE = "sources.json"
_WEIGHTS_FILE = "weights.json"


def save_chunks(sources: list[dict[str, object]],
                weights: list[dict[str, float]],
                index_dir: str | Path) -> None:
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    Path(index_dir, _SOURCES_FILE).write_text(json.dumps(sources))
    Path(index_dir, _WEIGHTS_FILE).write_text(json.dumps(weights))


def build_index(
        chunks: list[Chunk],
        texts: dict[str, str],
        index_dir: str) -> None:
    """Tokenize every chunk, compute BM25 weights, and persist them
    (plus each chunk's source location) under index_dir."""
    docs = [
        tokenize_chunk(
            f"{c.title} {c.file_path} "
            f"{chunk_text(c, texts)}",
            c.file_path,
        )
        for c in chunks
    ]
    tfs = count_terms(docs)
    lengths = doc_lengths(docs)
    idf_values = idf(document_frequency(tfs), len(docs))
    weights = bm25_weights(tfs, lengths, idf_values)

    sources = [
        {"file_path": c.file_path, "start": c.first_char_index,
         "end": c.last_char_index}
        for c in chunks
    ]
    save_chunks(sources, weights, index_dir)


@lru_cache
def _load_index(
        index_dir: str
) -> tuple[list[dict[str, float]], list[dict[str, int | str]]]:
    """Parse the persisted weights and source locations once per process;
    search_dataset calls search() once per question and would otherwise
    re-read the (multi-MB) weights file from disk every time."""
    weights = json.loads(Path(index_dir, _WEIGHTS_FILE).read_text())
    sources = json.loads(Path(index_dir, _SOURCES_FILE).read_text())
    return weights, sources


def search(query: str, k: int, index_dir: str) -> list[tuple[str, int, int]]:
    """Return the top-k (file_path, start, end) for the query."""
    weights_path = Path(index_dir, _WEIGHTS_FILE)
    sources_path = Path(index_dir, _SOURCES_FILE)
    if k <= 0:
        return []
    if not weights_path.exists() or not sources_path.exists():
        print(f"Index not found at {index_dir}. Run 'index' first.")
        return []
    query_tokens = tokenize_query(query)
    if not query_tokens:
        return []
    weights, sources = _load_index(index_dir)
    top = _search_weights(query_tokens, weights, k)
    return [
        (str(sources[i]["file_path"]), int(sources[i]["start"]),
         int(sources[i]["end"]))
        for i, _ in top
    ]
