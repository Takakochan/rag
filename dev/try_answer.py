from src.bm25_tantivy import search
from src.generator import generate_answer
from src.model import MinimalSource

question = "What is HTTP endpoint is used to dynamically load a LoRa adapter?"
# question = "when is the East coast meetup?"
sources = [MinimalSource(file_path=f, first_character_index=s, last_character_index=e)
           for f, s, e in search(question, 5, "data/processed/tantivy")]
print(f"Question: {question}")
print(generate_answer(question, sources))
print(f"{sources[0].file_path} [{sources[0].first_character_index}:{sources[0].last_character_index}]")
