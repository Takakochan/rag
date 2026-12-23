from fastapi import FastAPI, HTTPException, Query
from src import pipeline
from src.model import MinimalAnswer
from fastapi.responses import RedirectResponse

INDEX_DIR = "data/processed/tantivy"

app = FastAPI()



@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse("/docs")

@app.get("/search")
def search(query: str, k: int = 10, mode: str = "bm25") -> list:
    return pipeline.retrieve_sources(query, k, INDEX_DIR, mode=mode)


@app.post("/answer")
def answer(query: str, k: int) -> MinimalAnswer:
    try:
        return pipeline.answer(query, k, INDEX_DIR)
    except ValueError:
        raise HTTPException(status_code=400, detail=" ")
