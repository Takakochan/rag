from markdown_it import MarkdownIt
from src.model import Chunk
from src.chunkers.own import chunk_markdown, chunk_python
import re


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


def split_by_line(
        text: str,
        start: int,
        end: int,
        max_chunk_size: int
) -> list[tuple[int, int]]:
    """範囲を行の区切りで max_chunk_size 以下に分ける"""
    tokens = MarkdownIt().parse(text)
    lines = list[str]
    for t in tokens:
        if t.type == "heading_open":
            print(t.tag, t.map)
            lines.append(t.map)
    return lines


def line_starts(text) -> list[int]:
    """make a table of starting paragraphs. ast
    や markdown-it-py の行番号を、文字の位置に変換するのに使う
        \n	LF	Linux,macOS
        \r\n	CRLF Windows
        \r	CR	old macOS
        """
    starts = [0]
    starts.extend(m.end() for m in re.finditer(r"\r\n|\r|\n", text))
    if starts[-1] != len(text):
        starts.append(len(text))
    return starts
