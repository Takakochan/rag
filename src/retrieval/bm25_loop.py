from collections import Counter
from src.retrieval.bm25_formulas import term_weight


"""
    tf-idfは2つの統計量、term frequency (tf)と、
    inverse document frequency (idf) の積である。
    双方の統計量には、厳密な値を決定するために様々な手法が存在している。
    式は、文書やWebページにおけるキーワードやフレーズの重要性を定義することを目的とする。
"""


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
    """df: Document frequency Number of chunks which contains the term
    Args:
        tfs (list[Counter[str]]): _description_

    Returns:
        dict[str, int]: _description_
    """
    result: dict[str, int] = {}
    for tf in tfs:
        for term in tf:
            result[term] = result.get(term, 0) + 1
    return result


def bm25_weights(
    tfs: list[Counter[str]],
    lengths: list[int],
    idf_values: dict[str, float],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, float]]:
    """K(d) = k1 × (1 − b + b × |d| / avgdl)
    Args:
        tfs (list[Counter[str]]): term frequencies
        lengths (list[int]): Doc lengths
        idf_values (dict[str, float]): idfs
        k1 (float, optional): term frequency saturation（頭打ちの強さ）.
        Defaults to 1.5.
        b (float, optional): length normalization strength. Defaults to 0.75.

    Returns:
        list[dict[str, float]]: weight of tokens
    """
    avgdl = sum(lengths)/len(lengths)
    result: list[dict[str, float]] = []
    for tf, length in zip(tfs, lengths):
        weights: dict[str, float] = {}
        for term, freq in tf.items():
            weights[term] = term_weight(
                freq, length, avgdl,
                idf_values[term], k1, b
            )
        result.append(weights)
    return result


def search(
    query: list[str],
    weights: list[dict[str, float]],
    k: int,
) -> list[tuple[int, float]]:
    """全部のチャンクに点数を付けて、点数の高いチャンクを選ぶ
    入力：質問の単語のリスト（例：["lora", "config"]）、さっき作った weights、上位何件か k
    出力：(チャンクの番号, 点数) のリスト。点数の大きい順に k 件

    Args:
        query (list[str]): Tokenized query terms (one question).
        weights (list[dict[str, float]]): list of chunks [{d1 の表}, {d2 の表},
        {d3 の表}, {d4 の表}]
        k (int): Number of top chunks to return.

    Returns:
        list[tuple[int, float]]: _description_

weights                      ← リスト：チャンクの並び
 └ weights[0]                ← 辞書：d1 の「単語 → 点数」
    └ weights[0]["lora"]     ← 数：d1 での lora の点数 = 0.894
    """
    score: list[tuple[int, float]] = []
    for i, chunk_weights in enumerate(weights):
        total = 0.0
        for term in query:
            total += chunk_weights.get(term, 0.0)
        score.append((i, total))
    return sorted(score, key=lambda pair: pair[1], reverse=True)[:k]
