from sentence_transformers import SentenceTransformer
from pathlib import Path
import numpy as np
import json

from typing import List
from src.model import EmbeddingMeta
from src.model import Chunk
from src.chunker import chunk_text


_EMBEDDINGS = "embeddings.npy"  # ベクトル本体 (12443, 384)	np.save(path, embeddings)
_META_FILE = "embeddings_meta.json"  # EmbeddingMeta の中身	path.write_text(meta.model_dump_json(indent=2))


def load_model(model_name: str, max_seq_length: int = 200) -> SentenceTransformer:
    model = SentenceTransformer(model_name)   # ① モデルを作って変数に入れる
    model.max_seq_length = max_seq_length     # ② 読める長さを 128 に変える
    return model                              # ③ 設定済みのモデルを返す


def embed_texts(model: SentenceTransformer, texts: list[str],
                normalize: bool = True) -> np.ndarray:
    """Embedd sentence, L2 normalized"""
    return model.encode(texts, normalize_embeddings=normalize)      # (n, dim)
      # (dim,)


def save_embeddings(embeddings: np.ndarray, meta: EmbeddingMeta,
                    index_dir: str) -> None:
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    np.save(Path(index_dir, _EMBEDDINGS), embeddings)
    Path(index_dir, _META_FILE).write_text(meta.model_dump_json(indent=2))


def load_embeddings(index_dir: str,
                    n_chunks: int) -> tuple[np.ndarray, EmbeddingMeta]: ...
    # チャンク数が合わなければエラー



def build_index(
        chunks: list[Chunk], texts: dict[str, str], index_dir: str,
                model_name: str = "all-MiniLM-L6-v2") -> None:
    """load_model → テキストのリストを作る → embed_texts → EmbeddingMeta を作る → save_embeddings
    Args:
        chunks (list[Chunk]): _description_
        texts (dict[str, str]): _description_
        index_dir (str): _description_
        model_name (str, optional): _description_. Defaults to "all-MiniLM-L6-v2".
    """
    model = load_model(model_name)
    text_list: List[str] = []
    for c in chunks:
        text = chunk_text(c, texts)
        text_list.append(text)
    embedded_texts = embed_texts(model, text_list)
    meta = build_meta(model, model_name, embedded_texts)
    save_embeddings(embedded_texts, meta, index_dir)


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
    meta = EmbeddingMeta(
        model_name=model_name,
        n_dimensions=embeddings.shape[1],
        n_chunks=embeddings.shape[0],
        l2_normalize=normalize,
        max_seq_length=model.max_seq_length
        )
    return meta



def cosine_scores(E: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Similarity. E and q need to be L2 normalized

    Args:
        E (np.ndarray): L2 normalized CHUNK embedds
        q (np.ndarray): L2 normalized QUestion embedd

    Returns:
        np.ndarray: Similarity
    """
    return E @ q
