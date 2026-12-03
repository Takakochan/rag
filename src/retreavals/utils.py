from collections import Counter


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



def document_frequency(tfs: list[Counter[str]]) -> dict[str, int]: ...  # ② df
def idf(df: dict[str, int], n_docs: int) -> dict[str, float]: ...   # ③ IDF
