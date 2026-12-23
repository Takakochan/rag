from fastapi import FastAPI, HTTPException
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
    try:
        return pipeline.retrieve_sources(query, k, INDEX_DIR, mode=mode)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/answer")
def answer(query: str, k: int = 10) -> MinimalAnswer:
    try:
        return pipeline.answer(query, k, INDEX_DIR)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
