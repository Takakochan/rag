import numpy as np

from src.config import SEMANTIC_DIR
from src.semantic import (_semantic_index, _cosine_scores, _embed_query,
                          semantic_search)

query = "How do I enable LoRA in vLLM?"

# 中身を確認する
E, sources, model = _semantic_index(SEMANTIC_DIR)
q = _embed_query(model, query)
scores = _cosine_scores(E, q)
print("E:", E.shape, "q:", q.shape, "scores:", scores.shape)
print("min/max:", scores.min(), scores.max())
print("top 5 scores:", np.sort(scores)[-5:][::-1])

# 本番の関数
for s in semantic_search(query, 5, SEMANTIC_DIR):
    print(s.file_path, s.first_character_index, s.last_character_index)
