import sys

import fire
from pydantic import ValidationError

from src import pipeline
<<<<<<< HEAD
from src.bm25_tantivy import search as bm25_search
from src.config import DEFAULT_MAX_CHUNK_SIZE, SEMANTIC_DIR
=======
from src.config import DEFAULT_MAX_CHUNK_SIZE
>>>>>>> d11abee835a6fa7c4137b473ae38106e66af4a20
from src.evaluate import evaluate
from src.semantic import semantic_search


INDEX_DIR = "data/processed/tantivy"


class RAG:
    """RAG over the vLLM repository."""

    def index(self, max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
              semantic: bool = False) -> None:
        """Chunk data/raw/ and build the index under data/processed/.

        With --semantic, also build the sentence-embedding index.
        """
        if (isinstance(max_chunk_size, bool)
                or not isinstance(max_chunk_size, int)):
            raise ValueError("max_chunk_size must be an integer")
        if not 0 < max_chunk_size <= DEFAULT_MAX_CHUNK_SIZE:
            raise ValueError("max_chunk_size must be between 1 and "
                             f"{DEFAULT_MAX_CHUNK_SIZE}")
        if not isinstance(semantic, bool):
            raise ValueError(
                "semantic must be a flag: use --semantic or omit it")
        pipeline.index(max_chunk_size, INDEX_DIR, semantic)

<<<<<<< HEAD
    def search(self, query: str, k: int = 10, semantic: bool = False) -> None:
        """Print the top-k sources for one query."""
        _check_k(k)
        if semantic:
            results = [
                (s.file_path, s.first_character_index, s.last_character_index)
                for s in semantic_search(str(query), int(k), SEMANTIC_DIR)
            ]
        else:
            results = bm25_search(str(query), int(k), INDEX_DIR)
=======
    def search(self, query: str, k: int = 10, mode: str = "bm25") -> None:
        """Print the top-k sources for one query."""
        _check_k(k)
        results = pipeline.retrieve_sources(str(query), int(k), INDEX_DIR,
                                            mode=mode)
>>>>>>> d11abee835a6fa7c4137b473ae38106e66af4a20
        if not results:
            print("No results.")
        for s in results:
            print(f"{s.file_path} "
                  f"[{s.first_character_index}:{s.last_character_index}]")


    def search_dataset(
            self, dataset_path: str, k: int = 10,
            save_directory: str = "data/output/search_results",
<<<<<<< HEAD
            semantic: bool = False
=======
            mode: str = "bm25"
>>>>>>> d11abee835a6fa7c4137b473ae38106e66af4a20
    ) -> None:
        """Search every question of a dataset and save the results as JSON."""
        _check_k(k)
        pipeline.search_dataset(str(dataset_path), int(k),
                                str(save_directory), INDEX_DIR,
<<<<<<< HEAD
                                semantic=semantic)
=======
                                mode=mode)
>>>>>>> d11abee835a6fa7c4137b473ae38106e66af4a20

    def answer(self, query: str, k: int = 10) -> None:
        """Answer one query (not implemented yet)."""
        _check_k(k)
        if not isinstance(query, str):
            query = str(query)
        if not query.strip():
            raise ValueError("Query can not be empty")
        result = pipeline.answer(query, k, INDEX_DIR)
        print(result.answer)
        print()
        print("Sources:")
        for s in result.retrieved_sources:
            print(f"  {s.file_path} "
                  f"[{s.first_character_index}:{s.last_character_index}]")

    def answer_dataset(
            self, student_search_results_path: str,
            save_directory: str = "data/output/search_results_and_answer"
    ) -> None:
        pipeline.answer_dataset(student_search_results_path, save_directory)

    def evaluate(self, student_search_results_path: str,
                 dataset_path: str) -> None:
        """Report recall@k (not implemented yet)."""
        results = evaluate(student_search_results_path, dataset_path)
        for k, recall in results.items():
            print(f"Recall@{k}: {recall:.3f} ({recall:.1%})")


def _check_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer")


def main() -> None:
    try:
        fire.Fire(RAG)
    except (FileNotFoundError, ValueError, ValidationError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
