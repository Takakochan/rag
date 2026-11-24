from enum import Enum
from pydantic import BaseModel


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
    kind = ChunkKind
    title: str = ""
