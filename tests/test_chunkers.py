"""Tests for the hand-written chunkers (src/chunkers/own.py, src/textutils.py)."""
from src.chunkers.own import chunk_markdown, chunk_python
from src.model import Chunk
from src.textutils import line_starts, split_by_line

MAX = 2000


def assert_valid(text: str, chunks: list[Chunk], max_size: int = MAX) -> None:
    """Every chunk fits, chunks are in order without overlap,
    and together they keep all non-blank content of the file."""
    spans = [(c.first_char_index, c.last_char_index) for c in chunks]
    for s, e in spans:
        assert 0 < e - s <= max_size
    for (_, e1), (s2, _) in zip(spans, spans[1:]):
        assert e1 <= s2
    joined = "".join(text[s:e] for s, e in spans)
    assert joined.split() == text.split()


# ---------- textutils ----------

def test_line_starts_handles_all_newlines() -> None:
    assert line_starts("a\nb\r\nc\rd") == [0, 2, 5, 7, 8]


def test_line_starts_adds_sentinel() -> None:
    text = "a\nb"
    assert line_starts(text)[-1] == len(text)


def test_split_by_line_short_range_is_one_piece() -> None:
    assert split_by_line("hello\n", 0, 6, 10) == [(0, 6)]


def test_split_by_line_cuts_after_newline() -> None:
    text = "aaa\nbbb\nccc\n"
    pieces = split_by_line(text, 0, len(text), 8)
    assert pieces == [(0, 8), (8, 12)]


def test_split_by_line_long_line_is_hard_cut() -> None:
    text = "x" * 25
    assert split_by_line(text, 0, 25, 10) == [(0, 10), (10, 20), (20, 25)]


def test_split_by_line_respects_start_offset() -> None:
    text = "skip\n" + "a\n" * 10
    pieces = split_by_line(text, 5, len(text), 6)
    assert pieces[0][0] == 5 and pieces[-1][1] == len(text)


# ---------- markdown ----------

def test_markdown_splits_by_heading() -> None:
    text = ("# One\n" + "a" * 300 + "\n" + "# Two\n" + "b" * 300 + "\n")
    chunks = chunk_markdown("doc.md", text, MAX)
    assert [c.title for c in chunks] == ["One", "Two"]
    assert_valid(text, chunks)


def test_markdown_ignores_front_matter() -> None:
    text = "---\ntitle: x\n---\n# Real\n" + "a" * 300 + "\n"
    chunks = chunk_markdown("doc.md", text, MAX)
    assert "Real" in [c.title for c in chunks]
    assert_valid(text, chunks)


def test_markdown_long_section_is_split() -> None:
    text = "# Big\n" + ("line of text\n" * 500)
    chunks = chunk_markdown("doc.md", text, MAX)
    assert len(chunks) > 1
    assert all(c.title == "Big" for c in chunks)
    assert_valid(text, chunks)


def test_markdown_crlf() -> None:
    text = "# A\r\n" + "x\r\n" * 300 + "# B\r\n" + "y\r\n" * 300
    assert_valid(text, chunk_markdown("doc.md", text, MAX))


# ---------- python ----------

PY = '''import os

CONST = 1


def foo():
    return 1


class Bar:
    def baz(self):
        return 2
'''


def test_python_titles_are_definition_names() -> None:
    chunks = chunk_python("x.py", PY, MAX, min_section_size=0)
    titles = [c.title for c in chunks]
    assert "foo" in titles and "Bar" in titles
    assert_valid(PY, chunks)


def test_python_chunk_text_starts_with_def() -> None:
    chunks = chunk_python("x.py", PY, MAX, min_section_size=0)
    foo = next(c for c in chunks if c.title == "foo")
    assert PY[foo.first_char_index:foo.last_char_index].startswith("def foo")


def test_python_long_function_is_split() -> None:
    body = "".join(f"    x{i} = {i}\n" for i in range(500))
    text = "def big():\n" + body
    chunks = chunk_python("x.py", text, MAX)
    assert len(chunks) > 1
    assert_valid(text, chunks)


def test_python_syntax_error_falls_back() -> None:
    text = "def broken(:\n" + "pass\n" * 10
    assert_valid(text, chunk_python("x.py", text, MAX))


def test_python_small_max_chunk_size() -> None:
    assert_valid(PY, chunk_python("x.py", PY, 20), max_size=20)
