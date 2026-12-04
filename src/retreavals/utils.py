from collections import Counter
import math


def count_terms(docs: list[list[str]]) -> list[Counter[str]]:
    """tf: term frequency
    Args:
        docs (list[list[str]]): _description_

    Returns:
        list[Counter[str]]: _description_
    """
    counted: list[Counter[str]] = []
    for doc in docs:
        counts = Counter(doc)
        counted.append(counts)
    return counted


def doc_lengths(docs: list[list[str]]) -> list[int]:
    """|d|: number of token in the chunk(not whole number of words)
    like token.txt
    Args:
        docs (list[list[str]]): _description_

    Returns:
        list[int]: _description_
    """
    return [len(doc) for doc in docs]


def document_frequency(tfs: list[Counter[str]]) -> dict[str, int]:
    """df: Document frequency
    convert Counter to dict"""
    dics = {k: v for tf in tfs for k, v in tf.items()}
    return dics


def idf(df: dict[str, int], n_docs: int) -> dict[str, float]:   # ③ IDF
    """IDF: (N − df + 0.5) / (df + 0.5) + 1  =  (N + 1) / (df + 0.5)
    Args:
        df (dict[str, int]): _description_
        n_docs (int): _description_

    Returns:
        dict[str, float]: _description_
    """
    result: dict[str, float] = {}
    for k, v in df.items():
        result[k] = math.log(n_docs - v + 0.5) / (v + 0.5) + 1
    return result
