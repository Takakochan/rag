from src.hybrid import rrf_fusion
from src.model import MinimalSource


def _src(path: str) -> MinimalSource:
    return MinimalSource(file_path=path, first_character_index=0,
                         last_character_index=100)


def test_chunk_in_both_rankings_wins() -> None:
    a, x, b, c = _src("a.py"), _src("x.py"), _src("b.py"), _src("c.py")
    result = rrf_fusion([[a, x, b], [c, _src("b.py")]], k=3)
    assert result[0].file_path == "b.py"


def test_same_location_is_counted_once() -> None:
    result = rrf_fusion([[_src("a.py")], [_src("a.py")]], k=5)
    assert len(result) == 1


def test_returns_at_most_k() -> None:
    ranking = [_src(f"{i}.py") for i in range(10)]
    assert len(rrf_fusion([ranking], k=3)) == 3


def test_empty_rankings() -> None:
    assert rrf_fusion([[], []], k=5) == []
