from src.model import (
    MinimalSource, AnsweredQuestion, RagDataset, StudentSearchResults
)
from pathlib import Path

IoU_THRESHOLD = 0.05


def _intersection(a: MinimalSource, b: MinimalSource) -> int:
    intersection = (min(a.last_character_index, b.last_character_index)
                    - max(a.first_character_index, b.first_character_index))
    return intersection


def _union(a: MinimalSource, b: MinimalSource, inters: int) -> int:
    uni = ((a.last_character_index - a.first_character_index)
           + (b.last_character_index - b.first_character_index) - inters)
    return uni


def _iou(a: MinimalSource, b: MinimalSource) -> float:
    """calcurate Intersection over Union
    """
    inters = _intersection(a, b)
    uni = _union(a, b, inters)

    if inters <= 0:
        return 0.0
    if a.last_character_index <= b.first_character_index:
        return 0.0
    else:
        return inters/uni


def is_found(truth: MinimalSource, retrieved: list[MinimalSource]) -> bool:
    """Correct source should have same file_path,
    IoU is equal and greater than 0.05
    """

    for r in retrieved:
        if truth.file_path == r.file_path and _iou(truth, r) >= IoU_THRESHOLD:
            return True
    return False


def recall_at_k(truths: list[MinimalSource],
                retrieved: list[MinimalSource], k: int) -> float:
    # retrieved[:k] の中で見つかった truths の割合
    count = 0
    for truth in truths:
        if is_found(truth, retrieved[:k]):
            count += 1
    return count / len(truths)


def _make_dict(file_path: str) -> dict[str, list[MinimalSource]]:
    data = RagDataset.model_validate_json(
        Path(file_path).read_text())
    return {d.question_id: d.sources for d in data.rag_questions
            if isinstance(d, AnsweredQuestion)}


def evaluate(student_search_results_path: str, dataset_path: str,
             ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[int, float]:
    """2つのファイルを読む → question_id で突き合わせる → k ごとに平均"""
    truth_dict = _make_dict(dataset_path)
    student = StudentSearchResults.model_validate_json(
        Path(student_search_results_path).read_text())
    ks = tuple(k for k in ks if k <= student.k)
    scores: dict[int, list[float]] = {k: [] for k in ks}  # averages of @ks
    matched = 0
    for s in student.search_results:
        truths = truth_dict.get(s.question_id)
        if not truths:
            continue
        matched += 1
        for k in ks:
            scores[k].append(recall_at_k(truths, s.retrieved_sources, k))

    if matched == 0:
        raise ValueError("no question_id in common: is dataset_path an "
                         "AnsweredQuestions file for the same question set?")
    return {k: sum(v) / len(v) for k, v in scores.items()}
