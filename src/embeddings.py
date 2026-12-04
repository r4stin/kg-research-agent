# src/embeddings.py
"""Local text embeddings (SentenceTransformers) for chunks and queries."""
from functools import lru_cache
from typing import List

from src.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def _load_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Return L2-normalised embeddings for a list of strings."""
    model = _load_model()
    vectors = model.encode(
        list(texts),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def max_tokens() -> int:
    """Token limit of the embedding model."""
    return int(_load_model().max_seq_length)


def count_tokens(text: str) -> int:
    """Number of tokens in `text` for the embedding model."""
    return len(_load_model().tokenizer(text, add_special_tokens=True)["input_ids"])
