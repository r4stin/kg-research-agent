# src/tools/vector_search.py
from typing import List, Dict

import chromadb

from src.config import CHROMA_DB_PATH, CHROMA_COLLECTION
from src.embeddings import embed_texts


def vector_search(query: str, k: int = 5) -> List[Dict]:
    """
    Query the Chroma collection (config.CHROMA_COLLECTION) for the k most similar chunks.
    Returns a list of dicts: {text, paper_id, chunk_index, source, distance}.
    """
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    # get_collection (not get_or_create): if the index for this embedding
    # model has not been built, fail loudly instead of searching an empty one.
    collection = client.get_collection(name=CHROMA_COLLECTION, embedding_function=None)

    results = collection.query(
        query_embeddings=embed_texts([query]),
        n_results=k,
    )

    # Chroma returns lists per query; we have only one query.
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    hits: List[Dict] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        hit = {
            "text": doc,
            "distance": dist,
            "paper_id": meta.get("paper_id"),
            "chunk_index": meta.get("chunk_index"),
            "source": meta.get("source"),
        }
        hits.append(hit)

    return hits


if __name__ == "__main__":
    # quick manual test
    from pprint import pprint
    q = "What is a major challange in scholarly information retrieval?"
    pprint(vector_search(q, k=3))

