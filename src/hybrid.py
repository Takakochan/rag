from src.config import CORMACK_2009
from src.model import MinimalSource


def rrf_fusion(
        rankings: list[list[MinimalSource]], k: int
        ) -> list[MinimalSource]:
    """RRF(d) = Σ  1 / (c + rank_i(d))

    Args:
        rankings (_type_): _description_

    Returns:
        list[MinimalSource]: _description_
    """
    # dict key needs to be hash-able, therefore it is tuple instead of class
    scores: dict[tuple[str, int, int], float] = {}
    sources: dict[tuple[str, int, int], MinimalSource] = {}
    for ranking in rankings:  # each searchs(BM25, Semantic)
        for i, source in enumerate(ranking, 1):  # BM25[souce] etc
            key = (
                source.file_path, source.first_character_index,
                source.last_character_index
            )
            scores[key] = scores.get(key, 0.0) + 1 / (CORMACK_2009 + i)
            sources[key] = source
    tops = sorted(scores, key=lambda key: scores[key], reverse=True)[:k]
    return [sources[key] for key in tops]
