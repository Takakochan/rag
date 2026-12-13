from src.model import Chunk
from src.chunkers.own import chunk_markdown, chunk_python


def chunk_file(
        file_path: str,
        text: str,
        max_chunk_size: int
) -> list[Chunk]:
    chunk: list[Chunk]
    if file_path.endswith("py"):
        chunk = chunk_python(file_path, text, max_chunk_size)
    else:
        chunk = chunk_markdown(file_path, text, max_chunk_size)
    return chunk


def chunk_text(
        c: Chunk, texts: dict[str, str]) -> str:
    """extract chunks
    """
    return texts[c.file_path][c.first_char_index:c.last_char_index]

