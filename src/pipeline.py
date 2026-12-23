from pathlib import Path
from tqdm import tqdm
import time
import uuid
# from src.bm25_tantivy import build_index, search
# src/pipeline.py
from src.config import SEMANTIC_DIR
from src.retrieval.bm25 import build_index, search
from src.chunker import chunk_file
from src.corpus import collect_files, read_file
from src.model import (
    Chunk, MinimalSearchResults, MinimalSource,
    RagDataset, StudentSearchResults, StudentSearchResultsAndAnswer,
    MinimalAnswer)
from src.generator import generate_answer
from src.semantic import remove_semantic_index, semantic_search
from src.semantic import build_index as build_semantic_index
<<<<<<< HEAD
from src.config import SEMANTIC_DIR
=======
from src.hybrid import rrf_fusion
>>>>>>> d11abee835a6fa7c4137b473ae38106e66af4a20


def retrieve_sources(
        query: str, k: int, index_dir: str,
<<<<<<< HEAD
        semantic: bool = False
    ) -> list[MinimalSource]:
    """Return the top-k chunk locations for a query."""
    if semantic:
        return semantic_search(query, k, SEMANTIC_DIR)
    return [MinimalSource(file_path=f, first_character_index=s,
                          last_character_index=e)
            for f, s, e in search(query, k, index_dir)]
=======
        mode: str = "bm25"
) -> list[MinimalSource]:
    """Return the top-k chunk locations for a query."""
    if not query.strip():
        return []
    if mode == "bm25":
        return _bm25_sources(query, k, index_dir)
    if mode == "semantic":
        return semantic_search(query, k, SEMANTIC_DIR)
    if mode == "hybrid":
        return rrf_fusion(
            [_bm25_sources(query, k, index_dir),
             semantic_search(query, k, SEMANTIC_DIR)], k)
    raise ValueError(
        f"No such a mode name {mode!r}: use bm25, semantic, hybrid"
        )


def _bm25_sources(
        query: str, k: int, index_dir: str
        ) -> list[MinimalSource]:
    return [MinimalSource(
        file_path=f, first_character_index=s, last_character_index=e
        )
        for f, s, e in search(query, k, index_dir)]
>>>>>>> d11abee835a6fa7c4137b473ae38106e66af4a20


def index(max_chunk_size: int = 2000,
          index_dir: str = "data/processed/tantivy",
          semantic_search: bool = False) -> None:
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
    if semantic_search:
        build_semantic_index(chunks, texts, SEMANTIC_DIR)
    else:
        remove_semantic_index(SEMANTIC_DIR)
    print(
        f"{len(texts)} files, {len(chunks)} chunks, {time.time() - start:.1f}s"
    )


def search_dataset(dataset_path: str, k: int, save_directory: str,
                   index_dir: str = "data/processed/tantivy",
<<<<<<< HEAD
                   semantic: bool = False) -> None:
=======
                   mode: str = "bm25") -> None:
>>>>>>> d11abee835a6fa7c4137b473ae38106e66af4a20
    """_summary_
        Sellect chunks which are most likely applopriate to generate answer
    Args:
        dataset_path (str): _description_
        k (int): _description_
        save_directory (str): _description_
        index_dir (str, optional): _description_.
        Defaults to "data/processed/tantivy".
    """

    dataset = RagDataset.model_validate_json(Path(dataset_path).read_text())
    results = []
    for q in dataset.rag_questions:
<<<<<<< HEAD
        sources = retrieve_sources(q.question, k, index_dir, semantic)
=======
        sources = retrieve_sources(q.question, k, index_dir, mode)
>>>>>>> d11abee835a6fa7c4137b473ae38106e66af4a20
        results.append(MinimalSearchResults(
            question_id=q.question_id, question=q.question,
            retrieved_sources=sources))
    out = Path(save_directory) / Path(dataset_path).name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(StudentSearchResults(search_results=results, k=k)
                   .model_dump_json(indent=2))
    print(f"Saved {len(results)} results to {out}")


def answer_dataset(
        student_search_results_path: str, save_directory: str
        ) -> None:
    """_summary_
        Let LLm generate answer from StudentSearchedResults
        Reasd StudentSearchResults
           |
        Generate each answer
           |
        Make objects of StudentSearchResultsAndAnswer
           |
        Save to JSON

    Args:
        student_search_results_path (_type_): _description_
        save_directory (_type_): _description_
    """
    answers = []
    with open(student_search_results_path, "r", encoding="utf-8") as f:
        searched = StudentSearchResults.model_validate_json(f.read())
        for i in tqdm(searched.search_results, desc="Answering"):
            answer = generate_answer(i.question, i.retrieved_sources)
            answers.append(MinimalAnswer(
                question_id=i.question_id,
                question=i.question,
                retrieved_sources=i.retrieved_sources,
                answer=answer
                                         ))
        result = StudentSearchResultsAndAnswer(
            search_results=answers, k=searched.k
            )
    out = Path(save_directory) / Path(student_search_results_path).name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.model_dump_json(indent=2))
    print("answer_dataset done!!!")
# student_search_results_path の JSON を
# StudentSearchResults.model_validate_json で読む
# 1問ずつ generate_answer(r.question, r.retrieved_sources)
# を呼ぶ（tqdm で進捗バーを付ける）
# 結果を MinimalAnswer にする（r の中身 + answer）
# 全部を StudentSearchResultsAndAnswer(search_results=...,
# k=searched.k) にして、save_directory に同じファイル名で保存する
# search_dataset とほぼ同じ形なので、それを見ながら書けます
# __main__.py の answer_dataset メソッドで、print("not implemented yet") の代わりに
# pipeline.answer_dataset(...) を呼ぶ


def answer(query: str, k: int, index_dir: str) -> MinimalAnswer:
    """Retrieve context for one question and generate an answer."""
    sources = retrieve_sources(query, k, index_dir)
    if not sources:
        text = "I don't know."      # k=0 や検索結果なし → モデルを呼ばない
    else:
        text = generate_answer(query, sources)
    return MinimalAnswer(question_id=str(uuid.uuid4()), question=query,
                         retrieved_sources=sources, answer=text)
