from pathlib import Path
from src.config import INCLUDE_PATTERNS, RAW_ROOT, EXCLUDE_DIRS



# find files
def collect_files(
        root: Path = RAW_ROOT,
        patterns: tuple[str, ...] = INCLUDE_PATTERNS,
        ) -> list[str]:
    """_summary_
    collect file paths, dumped into tule, so, no dupplicate
    Args:
        root (Path, optional): _description_. Defaults to RAW_ROOT.
        patterns (tuple[str, ...], optional): _description_. Defaults to INCLUDE_PATTERNS.

    Returns:
        list[str]: _description_
    """

    found: set[Path] = set()
    for pattern in patterns:
        for path in root.glob(pattern):
            if not path.is_file() or path.is_symlink():
                continue
            if EXCLUDE_DIRS.intersection(path.parts):
                continue
            if path.stat().st_size == 0:
                continue
            found.add(path)
    return [p.as_posix() for p in sorted(found)]


#reading
def read_file(path: str) -> str | None:
    """_summary_
    read a file and return as str
    Args:
        path (str): _description_

    Returns:
        str | None: _description_
    """

    try:
        with open(path, "r", encoding="utf-8", newline="") as doc:
            return doc.read()
    except (UnicodeDecodeError, OSError):
        return None


def load_span(file_path: str, start: int, end: int) -> str:
    """_summary_
    fetch the text from MinimalSource

    Args:
        file_path (str): _description_
        start (int): _description_
        end (int): _description_

    Returns:
        str: _description_
    """
    text = read_file(file_path)
    if text is None:
        return ""
    return text[start:end]

