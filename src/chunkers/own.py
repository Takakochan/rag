from src.textutils import line_starts, split_by_line
from src.config import MIN_SECTION_SIZE
from src.model import Chunk, ChunkKind

import ast
import re
from markdown_it import MarkdownIt

_MD = MarkdownIt("commonmark")
_FRONT_MATTER = re.compile(
    r"\A---[ \t]*\r?\n.*?^---[ \t]*$", re.DOTALL | re.MULTILINE
)

Section = tuple[int, int, str]  # (start_char, end_char, title)


def _find_headings(text: str, starts: list[int]) -> list[tuple[int, str]]:
    """Return (line, title) for each top-level heading.

    Headings inside a leading YAML front matter block are ignored.
    """
    match = _FRONT_MATTER.match(text)
    front_end = match.end() if match else 0

    headings: list[tuple[int, str]] = []
    tokens = _MD.parse(text)
    for i, tok in enumerate(tokens):
        if tok.type != "heading_open" or tok.map is None or tok.level != 0:
            continue
        line = tok.map[0]
        if starts[line] < front_end:
            continue
        headings.append((line, tokens[i + 1].content))
    return headings


def _sections(
        starts: list[int],
        headings: list[tuple[int, str]]
) -> list[Section]:
    """Turn heading lines into character ranges, one per section."""
    n_lines = len(starts) - 1
    bounds = [(0, "")] + headings            # (0, "") は前置き
    sections: list[Section] = []
    for k, (line, title) in enumerate(bounds):
        next_line = bounds[k + 1][0] if k + 1 < len(bounds) else n_lines
        if next_line > line:                 # 空の節は捨てる
            sections.append((starts[line], starts[next_line], title))
    return sections


def _merge_small(
    sections: list[Section], max_chunk_size: int, min_size: int
) -> list[Section]:
    """Merge a too-short section into the next one if the result still fits."""
    merged: list[Section] = []
    for start, end, title in sections:
        if merged:
            p_start, p_end, p_title = merged[-1]
            if p_end - p_start < min_size and end - p_start <= max_chunk_size:
                merged[-1] = (p_start, end, p_title or title)
                continue
        merged.append((start, end, title))
    return merged


def _to_chunks(
    file_path: str, text: str, sections: list[Section], max_chunk_size: int
) -> list[Chunk]:
    """Split oversized sections and build Chunk objects, skipping blanks."""
    kind = ChunkKind.from_path(file_path)
    chunks: list[Chunk] = []
    for start, end, title in sections:
        for s, e in split_by_line(text, start, end, max_chunk_size):
            if text[s:e].strip():
                chunks.append(Chunk(
                    file_path=file_path, first_char_index=s, last_char_index=e,
                    kind=kind, title=title,
                ))
    return chunks


def chunk_markdown(
    file_path: str,
    text: str,
    max_chunk_size: int,
    min_section_size: int = MIN_SECTION_SIZE,
) -> list[Chunk]:
    """Split a Markdown file into chunks by heading.

    Args:
        file_path: Corpus path, e.g.
        data/raw/vllm-0.10.1/docs/features/lora.md.
        text: Full file content.
        max_chunk_size: Maximum chunk length in characters.
        min_section_size: Sections shorter than this are merged with the next.

    Returns:
        Chunks covering the file, each at most max_chunk_size characters.
    """
    starts = line_starts(text)
    headings = _find_headings(text, starts)
    sections = _merge_small(
        _sections(starts, headings), max_chunk_size, min_section_size
    )
    return _to_chunks(file_path, text, sections, max_chunk_size)


def chunk_text(file_path: str, text: str, max_chunk_size: int) -> list[Chunk]:
    """Split a plain-text file (e.g. CMakeLists.txt) by lines only."""
    return _to_chunks(file_path, text, [(0, len(text), "")], max_chunk_size)


def chunk_python(
    file_path: str,
    text: str,
    max_chunk_size: int,
    min_section_size: int = MIN_SECTION_SIZE,
) -> list[Chunk]:
    try:
        tree = ast.parse(text)
    except (ValueError, SyntaxError):
        return _to_chunks(file_path, text,
                          [(0, len(text), "")],
                          max_chunk_size)

    starts = line_starts(text)
    sections: list[Section] = []
    prev = 0
    for node in tree.body:
        if not isinstance(node,
                          (ast.FunctionDef,
                           ast.AsyncFunctionDef,
                           ast.ClassDef)):
            continue
        s = starts[node.lineno - 1]
        sections.append((prev, s, ""))
        e = starts[node.end_lineno or node.lineno]
        sections.append((s, e, getattr(node, "name", "")))
        prev = e
    sections.append((prev, len(text), ""))
    return _to_chunks(file_path, text, sections, max_chunk_size)
