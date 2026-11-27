from pathlib import Path
import re
import tantivy

from src.model import Chunk


def _schema() -> tantivy.Schema:
    schema_builder = tantivy.SchemaBuilder()
    schema_builder.add_text_field("file_path", stored=True)
    schema_builder.add_integer_field("start", stored=True)
    schema_builder.add_integer_field("end", stored=True)
    schema_builder.add_text_field("body", stored=False)
    return schema_builder.build()


def build_index(
        chunks: list[Chunk],
        texts: dict[str, str],
        index_dir: str) -> None:
    """Write every chunk into a tantivy index under index_dir."""
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    index = tantivy.Index(_schema(), path=index_dir, reuse=False)
    writer = index.writer()
    for c in chunks:
        body = texts[c.file_path][c.first_char_index:c.last_char_index]
        writer.add_document(tantivy.Document(
            file_path=c.file_path,
            start=c.first_char_index,
            end=c.last_char_index,
            body=f"{c.title} {c.file_path} {body}",
        ))
    writer.commit()


def search(query: str, k: int, index_dir: str) -> list[tuple[str, int, int]]:
    """Return the top-k (file_path, start, end) for the query."""
    words = re.findall(r"\w+", query)
    if not words or k <= 0:
        return []
    if not tantivy.Index.exists(index_dir):
        print(f"Index not found at {index_dir}. Run 'index' first.")
        return []
    index = tantivy.Index.open(index_dir)
    searcher = index.searcher()
    q = index.parse_query(" ".join(words), ["body"])
    results = []
    for _score, address in searcher.search(q, k).hits:
        doc = searcher.doc(address)
        results.append((doc["file_path"][0], doc["start"][0], doc["end"][0]))
    return results
