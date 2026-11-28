from pathlib import Path
from tqdm import tqdm
import time
from src.bm25_tantivy import build_index, search
from src.chunker import chunk_file
from src.corpus import collect_files, read_file
from src.model import Chunk, MinimalSearchResults, MinimalSource, RagDataset, StudentSearchResults


def index(max_chunk_size: int = 2000,
          index_dir: str = "data/processed/tantivy") -> None:
    start = time.time()
    texts: dict[str, str] = {}
    chunks: list[Chunk] = []
    for path in tqdm(collect_files(), desc="Indexing"):
        text = read_file(path)
        if text is None:
            continue
        texts[path] = text
        chunks.extend(chunk_file(path, text, max_chunk_size))
    build_index(chunks, texts, index_dir)
    print(f"{len(texts)} files, {len(chunks)} chunks, {time.time() - start:.1f}s")


def search_dataset(dataset_path: str, k: int, save_directory: str,
                   index_dir: str = "data/processed/tantivy") -> None:
    dataset = RagDataset.model_validate_json(Path(dataset_path).read_text())
    results = []
    for q in dataset.rag_questions:
        sources = [MinimalSource(file_path=f, first_character_index=s,
                                 last_character_index=e)
                   for f, s, e in search(q.question, k, index_dir)]
        results.append(MinimalSearchResults(
            question_id=q.question_id, question=q.question,
            retrieved_sources=sources))
    out = Path(save_directory) / Path(dataset_path).name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(StudentSearchResults(search_results=results, k=k)
                   .model_dump_json(indent=2))
    print(f"Saved {len(results)} results to {out}")


def answer_dataset()
