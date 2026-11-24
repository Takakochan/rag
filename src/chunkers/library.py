from semantic_text_splitter import MarkdownSplitter, TextSplitter

from src.model import Chunk, ChunkKind


def chunk_markdown(
        file_path: str,
        text: str,
        max_chunk_size: int
) -> list[Chunk]:
    """
    Split Markdown at semantic boundaries (headings, blocks) up to max size
    """
    splitter: MarkdownSplitter | TextSplitter
    if file_path.endswith("md"):
        splitter = MarkdownSplitter(max_chunk_size)
    else:
        splitter = TextSplitter(max_chunk_size)
    return [
        Chunk(file_path=file_path, first_char_index=s,
              last_char_index=s + len(c),
              kind=ChunkKind.DOCS) for s, c in splitter.chunk_indices(text)
    ]
