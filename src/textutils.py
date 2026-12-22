import re


def split_by_line(
        text: str,
        start: int,
        end: int,
        max_chunk_size: int
) -> list[tuple[int, int]]:
    """範囲を行の区切りで max_chunk_size 以下に分ける"""
    chunks: list[tuple] = []
    current = start
    while end - current > max_chunk_size:
        limit = current + max_chunk_size
        cut = max(text.rfind("\n", current, limit),
                  text.rfind("\r", current, limit))
        cut = limit if cut == -1 else cut + 1
        chunks.append((current, cut))
        current = cut
    if current < end:
        chunks.append((current, end))
    return chunks


def line_starts(text: str) -> list[int]:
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
