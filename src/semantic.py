from sentence_transformers import SentenceTransformer
from pathlib import Path
from pydantic import TypeAdapter
import numpy as np
import functools
import hashlib

from src.model import Chunk, MinimalSource, EmbeddingMeta, FileManifest
from src.chunker import chunk_text


_EMBEDDINGS = "embeddings.npy"  # ベクトル本体 (12443, 384)	np.save(path, embeddings)
_META_FILE = "embeddings_meta.json"  # EmbeddingMeta の中身
_CHUNKS_FILE = "chunks.json"
_MANIFEST_FILE = "manifest.json"
_SOURCES = TypeAdapter(list[MinimalSource])


def load_model(
        model_name: str, max_seq_length: int = 128) -> SentenceTransformer:
    model = SentenceTransformer(model_name)   # ① モデルを作って変数に入れる
    model.max_seq_length = max_seq_length     # ② 読める長さを 128 に変える
    return model                              # ③ 設定済みのモデルを返す


def embed_texts(model: SentenceTransformer, texts: list[str],
                normalize: bool = True, show_progress_bar: bool = False
                ) -> np.ndarray:
    """Embedd sentence, L2 normalized"""
    return model.encode(texts, normalize_embeddings=normalize,
                        show_progress_bar=show_progress_bar)


def save_embeddings(embeddings: np.ndarray, sources: list[MinimalSource],
                    meta: EmbeddingMeta, index_dir: str | Path) -> None:
    """Save embeddings, chunk locations and metadata (metadata last)."""
    if embeddings.ndim != 2:
        raise ValueError(
            f"embeddings must be 2-D, got shape {embeddings.shape}"
            )
    if not (embeddings.shape[0] == len(sources) == meta.n_chunks):
        raise ValueError(
            f"count mismatch: {embeddings.shape[0]} embeddings, "
            f"{len(sources)} sources, meta says {meta.n_chunks}"
        )
    # Remove meta first: an interrupted save then fails to load
    Path(index_dir, _META_FILE).unlink(missing_ok=True)
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    np.save(Path(index_dir, _EMBEDDINGS), embeddings)
    Path(index_dir, _CHUNKS_FILE).write_bytes(
        _SOURCES.dump_json(sources, indent=2))
    Path(index_dir, _META_FILE).write_text(meta.model_dump_json(indent=2))


def load_embeddings(
        semantic_dir: str,
        ) -> tuple[np.ndarray, list[MinimalSource], EmbeddingMeta]:
    """Load embeddings

    Args:
        semantic_dir (str): _description_

    Raises:
        FileNotFoundError: _description_
        ValueError: _description_
        ValueError: _description_

    Returns:
        tuple[np.ndarray, list[MinimalSource], EmbeddingMeta]: _description_
    """
    meta_path = Path(semantic_dir, _META_FILE)
    if not meta_path.exists():
        raise FileNotFoundError(
            "no embedding index: run " 
            "`uv run python -m src index --semantic` first"
            )
    meta = EmbeddingMeta.model_validate_json(meta_path.read_text())
    embeddings = np.load(Path(semantic_dir, _EMBEDDINGS), mmap_mode="r")
    sources = _SOURCES.validate_json(
        Path(semantic_dir, _CHUNKS_FILE).read_bytes()
        )
    if embeddings.ndim != 2 or embeddings.shape[1] != meta.n_dimensions:
        raise ValueError(f"unexpected embeddings shape {embeddings.shape}")
    if not meta.l2_normalize:
        raise ValueError("Embeddings are not L2-normalised:"
                         " run 'index --semantic' again ")
    if not (embeddings.shape[0] == len(sources) == meta.n_chunks):
        raise ValueError("embedding files do not match: "
                         "run `index --semantic` again")
    return embeddings, sources, meta


def build_index(
        chunks: list[Chunk], texts: dict[str, str], index_dir: Path,
        model_name: str = "all-MiniLM-L6-v2") -> None:
    """load_model → テキストのリストを作る → embed_texts →
    EmbeddingMeta を作る → save_embeddings
    Args:
        chunks (list[Chunk]): _description_
        texts (dict[str, str]): _description_
        index_dir (str): _description_
        model_name (str, optional): Defaults to "all-MiniLM-L6-v2".
    """
    model = load_model(model_name)
    text_list: list[str] = []
    sources: list[MinimalSource] = []
    current_hashes = _file_hashes(texts)
    old_manifest = _file_load(index_dir)
    unchanged = {
        path for path, h in current_hashes.items()
        if old_manifest.file_hashes.get(path) == h
        }
    for c in chunks:
        if c.file_path in unchanged:
            continue
        text = chunk_text(c, texts)
        text_list.append(text)
        sources.append(
            MinimalSource(file_path=c.file_path,
                          first_character_index=c.first_char_index,
                          last_character_index=c.last_char_index,
                          ))
    try:
        old_embeddings, old_sources, _ = load_embeddings(index_dir)
    except FileNotFoundError:
        old_embeddings, old_sources = np.empty(
            (0, model.get_sentence_embedding_dimension())), []
    mask = [old.file_path in unchanged for old in old_sources]
    # mask make something like [True, False, False]
    reused_sources = [
        souce for souce, keep in zip(old_sources, mask) if keep
        ]
    reused_embeddings = old_embeddings[mask]

    if not text_list:
        embedded_texts = reused_embeddings
    else:
        embedded_texts = np.concatenate(
            [embed_texts(model, text_list, show_progress_bar=True),
             reused_embeddings]
            )
    meta = build_meta(model, model_name, embedded_texts)
    sources = sources + reused_sources
    save_embeddings(embedded_texts, sources, meta, index_dir)
    _save_manifest(index_dir, current_hashes)
    _semantic_index.cache_clear()


def remove_semantic_index(semantic_dir: Path) -> None:
    """Delete the embedding files so that no stale embeddings are left behind.
    """
    for name in (_EMBEDDINGS, _META_FILE, _CHUNKS_FILE):
        Path(semantic_dir, name).unlink(missing_ok=True)
    _semantic_index.cache_clear()


def build_meta(
        model: SentenceTransformer,
        model_name: str,
        embeddings: np.ndarray,
        normalize: bool = True,
) -> EmbeddingMeta:
    """メタ情報も一緒に保存する。 embeddings_meta.json にモデル名（all-MiniLM-L6-v2）、
    次元数、チャンク数、正規化したかどうかを書いておきます。
    読み込み時に「チャンク数が chunks.json と一致するか」を確認すれば、
    index だけ作り直してベクトルが古いまま、というずれを検出できます。
    これは後のキャッシュや差分更新（ボーナス3と4）でも役に立ちます。"""
    max_len = model.max_seq_length
    if not isinstance(max_len, int):
        raise ValueError("model.max_seq_length is not an int")
    meta = EmbeddingMeta(
        model_name=model_name,
        n_dimensions=embeddings.shape[1],
        n_chunks=embeddings.shape[0],
        l2_normalize=normalize,
        max_seq_length=max_len
        )
    return meta


def _embed_query(model: SentenceTransformer, query: str,
                 normalize: bool = True) -> np.ndarray:
    """Embed one query into a (dim,) vector."""
    return embed_texts(model, [query], normalize)[0]


def _cosine_scores(E: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Similarity. E and q need to be L2 normalized

    Args:
        E (np.ndarray): L2 normalized CHUNK embedds
        q (np.ndarray): L2 normalized QUestion embedd

    Returns:
        np.ndarray: Similarity
    """
    return E @ q


@functools.lru_cache(maxsize=1)
def _semantic_index(
    semantic_dir: str
) -> tuple[np.ndarray, list[MinimalSource], SentenceTransformer]:
    embeddings, sources, meta = load_embeddings(semantic_dir)
    model = load_model(meta.model_name, meta.max_seq_length)
    return embeddings, sources, model


def semantic_search(query: str, k: int,
                    semantic_dir: Path) -> list[MinimalSource]:
    """Return the k chunks most similar to the query."""
    if k <= 0:
        return []
    # 埋め込み・出典・モデルを用意する（4の関数から）
    embeddings, sources, model = _semantic_index(semantic_dir)
    # 質問をベクトルにする（embed_query）
    query_v = _embed_query(model, query)
    # 全チャンクとの類似度を出す（cosine_scores）
    scores = _cosine_scores(embeddings, query_v)
    # スコアの高い順に k 個の行番号を取る
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    # その行番号の sources を返す
    return [sources[i] for i in top]


def _save_manifest(semantic_dir: Path, hashes: dict[str, str]) -> None:
    Path(semantic_dir, _MANIFEST_FILE).write_text(
        FileManifest(file_hashes=hashes).model_dump_json(indent=2)
    )


def _file_hashes(texts: dict[str, str]) -> dict[str, str]:
    """
    hash per file, used to detect changed files"""
    return {path: hashlib.sha256(text.encode()).hexdigest()
            for path, text in texts.items()}


def _file_load(semantic_dir: Path) -> FileManifest:
    path = Path(semantic_dir, _MANIFEST_FILE)
    if not path.exists():
        return FileManifest(file_hashes={})
    return FileManifest.model_validate_json(path.read_text())
