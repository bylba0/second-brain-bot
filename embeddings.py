"""
Локальные эмбеддинги через sentence-transformers.
Модель качается один раз при первом запуске (~120 МБ) и работает офлайн дальше.
"""
import struct
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL_NAME


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    # lru_cache гарантирует, что модель грузится в память только раз за процесс
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def embed_text(text: str) -> list[float]:
    """Возвращает эмбеддинг текста как список float."""
    model = _get_model()
    # e5-модели ожидают префикс "query: " / "passage: " для лучшего качества
    prefixed = f"passage: {text}"
    vector = model.encode(prefixed, normalize_embeddings=True)
    return vector.tolist()


def embed_query(text: str) -> list[float]:
    """Эмбеддинг для поискового запроса (отдельный префикс важен для e5)."""
    model = _get_model()
    prefixed = f"query: {text}"
    vector = model.encode(prefixed, normalize_embeddings=True)
    return vector.tolist()


def serialize_vector(vector: list[float]) -> bytes:
    """sqlite-vec хранит векторы как raw float32 bytes."""
    return struct.pack(f"{len(vector)}f", *vector)
