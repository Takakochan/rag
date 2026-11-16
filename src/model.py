from pydantic import BaseModel, Field
from typing import List


class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int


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
 Your data models must use pydantic for validation and type safety: the structures
you exchange between stages, such as those in the Data Models section. Service or
orchestration classes (indexer, retriever, pipeline, etc.) do not have to be pydantic."""



