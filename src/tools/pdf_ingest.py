# src/tools/pdf_ingest.py
from pathlib import Path
from typing import List, Dict
import uuid

import chromadb
from pypdf import PdfReader

from src.config import PDF_STORAGE, CHROMA_DB_PATH, CHROMA_COLLECTION, EMBEDDING_MODEL
from src.embeddings import embed_texts, count_tokens, max_tokens


def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n".join(pages)


def chunk_text(
    text: str,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
) -> List[str]:
    """
    Very simple character-based chunking with overlap.
    Rough heuristic: ~4 chars ≈ 1 token, so 1200 chars ≈ 300 tokens.
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - chunk_overlap

    return chunks


def build_or_update_vector_store():
    """
    Walk over PDF_STORAGE, ingest all PDFs, and store chunks in Chroma.
    This is idempotent-ish: we generate ids that include the filename
    so you can later detect duplicates if you want.
    """
    pdf_dir = Path(PDF_STORAGE)
    pdf_files = sorted(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDFs found in {pdf_dir}. Add at least one and rerun.")
        return

    print(f"Found {len(pdf_files)} PDF(s) in {pdf_dir}")

    # Set up Chroma persistent client
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    # We compute embeddings ourselves (embed_texts) and hand Chroma the
    # vectors, so Chroma only stores and searches them. Cosine distance.
    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        embedding_function=None,
        metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL},
    )

    all_documents: List[str] = []
    all_metadatas: List[Dict] = []
    all_ids: List[str] = []

    for pdf_path in pdf_files:
        paper_id = pdf_path.stem  # filename without extension
        print(f"Processing {pdf_path.name} (paper_id={paper_id})")

        text = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(text)

        for idx, chunk in enumerate(chunks):
            if not chunk.strip():
                continue

            chunk_id = f"{paper_id}::chunk-{idx:04d}"

            all_documents.append(chunk)
            all_metadatas.append(
                {
                    "paper_id": paper_id,
                    "chunk_index": idx,
                    "source": str(pdf_path.name),
                }
            )
            all_ids.append(chunk_id)

    if not all_documents:
        print("No non-empty chunks to add.")
        return

    # Report chunks the embedding model will truncate (it reads at most
    # max_tokens() tokens; the rest of the chunk would not be searchable).
    limit = max_tokens()
    too_long = sum(count_tokens(doc) > limit for doc in all_documents)
    print(f"Embedding model: {EMBEDDING_MODEL} (token limit {limit}); "
          f"{too_long} of {len(all_documents)} chunks exceed it.")

    print(f"Writing {len(all_documents)} chunks to Chroma collection {CHROMA_COLLECTION!r}...")

    # upsert: re-running ingestion overwrites chunks with the same id
    # instead of failing or duplicating them.
    collection.upsert(
        ids=all_ids,
        documents=all_documents,
        metadatas=all_metadatas,
        embeddings=embed_texts(all_documents),
    )

    print("Ingestion complete.")


if __name__ == "__main__":
    build_or_update_vector_store()
