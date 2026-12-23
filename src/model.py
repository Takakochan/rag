from pydantic import BaseModel, Field
from typing import List
from enum import Enum
import uuid


class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    answer: str


class StudentSearchResults(BaseModel):
    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    search_results: List[MinimalAnswer]
    k: int


"""
 Your data models must use pydantic for
 validation and type safety: the structures
you exchange between stages, such as those
in the Data Models section. Service or
orchestration classes (indexer, retriever,
pipeline, etc.) do not have to be pydantic."""


class ChunkKind(str, Enum):
    CODE = "code"
    DOCS = "docs"

    @classmethod
    def from_path(cls, path: str) -> "ChunkKind":
        return cls.CODE if path.endswith("py") else cls.DOCS


class Chunk(BaseModel):
    file_path: str
    first_char_index: int
    last_char_index: int
    kind: ChunkKind
    title: str = ""


class EmbeddingMeta(BaseModel):
    """Metadata describing how the chunk embeddings were built."""
    model_name: str
    n_dimensions: int
    n_chunks: int = Field(gt=0)
    l2_normalize: bool
    max_seq_length: int

class FileManifest(BaseModel):
    file_hashes: dict[str, str]