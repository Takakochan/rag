from pathlib import Path

from src.model import Chunk, ChunkKind
from src.retreaval.bm25 import build_index, search


def test_build_index_then_search_finds_the_right_chunk(
        tmp_path: Path) -> None:
    lora_text = "LoRA adapters let you fine-tune models cheaply."
    server_text = "def start_server(): pass"
    texts = {
        "data/raw/project/lora.md": lora_text,
        "data/raw/project/server.py": server_text,
    }
    chunks = [
        Chunk(file_path="data/raw/project/lora.md",
              first_char_index=0, last_char_index=len(lora_text),
              kind=ChunkKind.DOCS, title="LoRA"),
        Chunk(file_path="data/raw/project/server.py",
              first_char_index=0, last_char_index=len(server_text),
              kind=ChunkKind.CODE, title=""),
    ]
    index_dir = str(tmp_path / "index")

    build_index(chunks, texts, index_dir)
    results = search("How do I use LoRA adapters?", 1, index_dir)

    assert results == [("data/raw/project/lora.md", 0, len(lora_text))]


def test_search_without_an_index_returns_empty(tmp_path: Path) -> None:
    assert search("anything", 5, str(tmp_path / "missing")) == []


def test_search_with_k_zero_returns_empty(tmp_path: Path) -> None:
    texts = {"a.py": "def f(): pass"}
    chunks = [Chunk(file_path="a.py", first_char_index=0,
                    last_char_index=len(texts["a.py"]),
                    kind=ChunkKind.CODE, title="")]
    index_dir = str(tmp_path / "index")
    build_index(chunks, texts, index_dir)

    assert search("f", 0, index_dir) == []
