files = "data/raw"

""" Σ_{t ∈ q} [ IDF(t) × tf(t,d) × (k1 + 1) / (tf(t,d) + K(d)) ]

    d = chunk
    t = token

Σ_{t ∈ q}: sigma = sum(t for t in q)

tf(t,d): How many times t appear in d tf= term frequency

K(d) = k1 × (1 − b + b × |d| / avgdl)

|d|：チャンク d のトークン数（文字数ではありません）

bias
b：長さをどれくらい気にするか（0〜1）
b を変えると、K はこう変わります。
b	  平均の0.5倍	平均と同じ	平均の1.5倍
0	  1.5	       1.5	     1.5
0.75  0.9375	   1.5	     2.0625
1	  0.75	       1.5       2.25

b = 0：長さをまったく気にしない（K はいつも k1）
b = 1：長さに比例して割り引く
b = 0.75：その中間（よく使われる値）


"""



