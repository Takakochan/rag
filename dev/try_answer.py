from src.bm25_tantivy import search
from src.generator import generate_answer
from src.model import MinimalSource

question = "What is HTTP endpoint is used to dynamically load a LoRa adapter?"
sources = [MinimalSource(file_path=f, first_character_index=s, last_character_index=e)
           for f, s, e in search(question, 5, "data/processed/tantivy")]

print(generate_answer(question, sources))

