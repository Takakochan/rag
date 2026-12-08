import math


def idf(df: dict[str, int], n_docs: int) -> dict[str, float]:
    """IDF: (N − df + 0.5) / (df + 0.5) + 1  =  (N + 1) / (df + 0.5)
    N: コーパスに含まれる文書の総数 N =|D|
    |{d∈D:t∈d}| : 単語tが出現する文書の数 （すなわち、 tf(t,d)≠0でなくてはならない）。 もしその語がコーパスに存在しない場合、これはゼロ除算を招く。それゆえに、分母を1+|{d∈D:t∈d}|と調整するのが一般的である。
    Lucene varian see README
    Args:
        df (dict[str, int]): _description_
        n_docs (int): _description_

    Returns:
        dict[str, float]: _description_
    """
    result: dict[str, float] = {}
    for k, v in df.items():
        result[k] = math.log((n_docs - v + 0.5) / (v + 0.5) + 1)
    return result


def term_weight(
    tf: int,
    length: int,
    avgdl: float,
    idf_value: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """
    K = k1 × (1 − b + b × length / avgdl)     ← ステップ2：長さの調整
    weight = idf_value × tf × (k1 + 1) / (tf + K)  ← ステップ3と4：tf の部分 × IDF
    Args:
        tf (int): term frequency
        length (int): length
        avgdl (float): _description_
        idf_value (float): _description_
        k1 (float, optional): term frequency saturation（頭打ちの強さ）. Defaults to 1.5.
        b (float, optional): length normalization strength Defaults to 0.75.
    Returns:
        float: _description_
    """
    K = k1 * (1 - b + b * (length / avgdl))
    return idf_value * tf * (k1 + 1) / (tf + K)
