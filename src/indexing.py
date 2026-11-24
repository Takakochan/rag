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
<<<<<<< HEAD






#find files
def collect_files() -> List[str]:
    target_dir = Path(".")
    extensions = {".py", ".md"}
    return [
        file for file in target_dir.rglob("*")
        if file.is_file() and file.suffix.lower() in extensions
    ]


#reading
def reading(files: list[str])-> None:
    for file_name in files:
        with open(file_name, "r", encoding="utf-8", newline="") as doc:
            doc



=======
>>>>>>> 235da88 (chunker, config,)
