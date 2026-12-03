# src/embeddings.py
"""
Local text embeddings (SentenceTransformers).

One function, embed_texts(), is used for both chunks (at ingestion) and
questions (at search time), so both always live in the same vector space.
The model name comes from config.EMBEDDING_MODEL. It runs on CPU, needs no
API key, and gives the same vectors on every run.
"""
from functools import lru_cache
from typing import List

from src.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def _load_model():
    # Imported here so that code which never embeds does not load torch.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of strings. Vectors are L2-normalised, so cosine similarity
    is just the dot product and distances are comparable across queries.

    Text longer than the model's token limit is truncated by the model;
    max_tokens() and count_tokens() let callers check for that.
    """
    model = _load_model()
    vectors = model.encode(
        list(texts),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def max_tokens() -> int:
    """Longest input (in tokens) the model reads before truncating."""
    return int(_load_model().max_seq_length)


def count_tokens(text: str) -> int:
    """Number of tokens the embedding model sees for this text."""
    return len(_load_model().tokenizer(text, add_special_tokens=True)["input_ids"])
