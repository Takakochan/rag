from typing import Final
from pathlib import Path

RAW_ROOT: Final[Path] = Path("data/raw/vllm-0.10.1")
DEFAULT_RAW_DIR: Final[str] = "data/raw"
DEFAULT_INDEX_DIR: Final[str] = "data/processed"
DEFAULT_MAX_CHUNK_SIZE: Final[int] = 2000
EXCLUDE_DIRS: Final[frozenset[str]] = frozenset({".git", "__pycache__"})
MODEL_NAME: Final[str] = "Qwen/Qwen3-0.6B"
DEFAULT_INCLUDE: Final[tuple[str, ...]] = (
    "vllm/**/*.py", "docs/**/*.md", "*.md", "*.txt"
)
MIN_SECTION_SIZE: Final[int] = 200
SEMANTIC_DIR: Final[Path] = Path("data/processed/semantic")
CORMACK_2009: Final[int] = 60
