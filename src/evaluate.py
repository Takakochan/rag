from src.model import MinimalSource


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """calcurate Intersection over Union
    """
    intersection = min(a.last_character_index, b.last_character_index)
    - max(a.first_character_index, b.first_character_index)

    whole = (a.last_character_index - a.first_character_index)
    + (b.last_character_index - b.first_character_index) - intersection
    if intersection <= 0:
        return 0.0
    if a.last_character_index <= b.first_character_index:
        return 0.0
    else:
        return intersection/whole



def is_found(truth: MinimalSource, retrieved: list[MinimalSource]) -> bool:

    # retrieved のどれかと IoU >= 0.05 なら True

def recall_at_k(truths: list[MinimalSource],
                retrieved: list[MinimalSource], k: int) -> float: ...
    # retrieved[:k] の中で見つかった truths の割合

def evaluate(student_search_results_path: str, dataset_path: str,
             ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[int, float]: ...
    # 2つのファイルを読む → question_id で突き合わせる → k ごとに平均
