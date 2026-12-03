# src/pipelines/build_kg.py
"""
Build the Neo4j knowledge graph from all chunks in the vector store.

Usage:
  python -m src.pipelines.build_kg --dry-run       # count the LLM calls
  python -m src.pipelines.build_kg --max-calls 50  # partial run
  python -m src.pipelines.build_kg                 # resume / finish
  python -m src.pipelines.build_kg --from-cache    # write cache to Neo4j, no LLM
"""
import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import chromadb

from src.config import BASE_DIR, CHROMA_COLLECTION, CHROMA_DB_PATH
from src.models.agent_messages import RetrievedChunk, RetrievedContext
from src.models.evidence import EvidenceItem, EvidenceResponse

BUILD_QUESTION = "What are the key factual claims made in this passage?"

CACHE_PATH = BASE_DIR / "data" / "kg_build" / "extractions.jsonl"

_REFERENCES_HEADING = re.compile(r"(?m)^\s*(References|REFERENCES)\s*$")


def _alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def load_chunks() -> List[RetrievedChunk]:
    """All chunks, ordered by paper and position."""
    col = chromadb.PersistentClient(path=CHROMA_DB_PATH).get_collection(CHROMA_COLLECTION)
    got = col.get(include=["documents", "metadatas"])
    chunks = [
        RetrievedChunk(chunk=doc, paper_id=m["paper_id"], chunk_index=m["chunk_index"], source=m["source"])
        for doc, m in zip(got["documents"], got["metadatas"])
    ]
    return sorted(chunks, key=lambda c: (c.paper_id, c.chunk_index))


def drop_reference_chunks(chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
    """Drop each paper\'s chunks after its "References" heading."""
    last_heading: Dict[str, int] = {}
    for c in chunks:
        if _REFERENCES_HEADING.search(c.chunk):
            last_heading[c.paper_id] = max(last_heading.get(c.paper_id, -1), c.chunk_index)
    return [c for c in chunks if c.chunk_index <= last_heading.get(c.paper_id, 10**9)]


def read_cache() -> Dict[Tuple[str, int], List[dict]]:
    done: Dict[Tuple[str, int], List[dict]] = {}
    if CACHE_PATH.exists():
        for line in CACHE_PATH.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[(rec["paper_id"], rec["chunk_index"])] = rec["items"]
    return done


def extract_chunk(chunk: RetrievedChunk) -> List[dict]:
    """Extract claims, evidence and entities for one chunk (one LLM call)."""
    from src.agents.evidence_agent import run_evidence_agent

    ctx = RetrievedContext(query=BUILD_QUESTION, chunks=[chunk])
    batch = run_evidence_agent(ctx, BUILD_QUESTION)
    items = []
    for it in batch.items:
        fixed = it.model_copy(update={
            "paper_id": chunk.paper_id, "chunk_index": chunk.chunk_index, "source": chunk.source,
        })
        items.append(fixed.model_dump())
    return items


def write_graph(cache: Dict[Tuple[str, int], List[dict]]) -> None:
    from src.kg.kg_client import Neo4jClient

    client = Neo4jClient()
    try:
        for (_paper_id, _idx), items in sorted(cache.items()):
            if items:
                client.upsert_evidence_response(
                    EvidenceResponse(question=BUILD_QUESTION, items=[EvidenceItem(**i) for i in items])
                )
        print("Graph now contains:", client.counts())
    finally:
        client.close()


def report(cache: Dict[Tuple[str, int], List[dict]], chunks: List[RetrievedChunk]) -> None:
    """Print extraction statistics."""
    text_of = {(c.paper_id, c.chunk_index): _alnum(c.chunk) for c in chunks}
    items = [(key, it) for key, its in cache.items() for it in its]
    verbatim = sum(_alnum(it["evidence_sentence"]) in text_of.get(key, "") for key, it in items)
    with_entities = sum(bool(it.get("entities")) for _, it in items)
    print(f"Chunks extracted: {len(cache)}; chunks with no claims: {sum(not v for v in cache.values())}")
    print(f"Claims: {len(items)}; evidence sentence found word-for-word in its chunk: {verbatim}; "
          f"claims with at least one entity: {with_entities}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the number of LLM calls and stop")
    ap.add_argument("--max-calls", type=int, default=None, help="stop after this many LLM calls")
    ap.add_argument("--sleep", type=float, default=5.0, help="seconds to wait between LLM calls")
    ap.add_argument("--attempts", type=int, default=3, help="tries per chunk before giving up on it")
    ap.add_argument("--from-cache", action="store_true", help="no LLM calls; write the cache to Neo4j")
    args = ap.parse_args()

    all_chunks = load_chunks()
    chunks = drop_reference_chunks(all_chunks)
    cache = read_cache()
    todo = [c for c in chunks if (c.paper_id, c.chunk_index) not in cache]

    print(f"Corpus: {len(all_chunks)} chunks; after dropping reference lists: {len(chunks)}; "
          f"already extracted: {len(chunks) - len(todo)}; LLM calls still needed: {len(todo)}")
    if args.dry_run:
        return

    if not args.from_cache:
        if args.max_calls is not None:
            todo = todo[: args.max_calls]
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        failures_in_a_row = 0
        with CACHE_PATH.open("a") as fh:
            for n, chunk in enumerate(todo, start=1):
                items, error = None, None
                for attempt in range(1, args.attempts + 1):
                    try:
                        items = extract_chunk(chunk)
                        break
                    except Exception as e:
                        error = e
                        if attempt < args.attempts:
                            time.sleep(30 * attempt)
                if items is None:
                    failures_in_a_row += 1
                    print(f"[{n}/{len(todo)}] {chunk.paper_id}#{chunk.chunk_index} FAILED "
                          f"after {args.attempts} attempts: {str(error)[:120]}", flush=True)
                    if failures_in_a_row >= 5:
                        print("5 chunks failed in a row; stopping. Check key, quota and model name, then rerun.")
                        break
                    continue
                failures_in_a_row = 0
                rec = {"paper_id": chunk.paper_id, "chunk_index": chunk.chunk_index, "items": items}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                cache[(chunk.paper_id, chunk.chunk_index)] = items
                print(f"[{n}/{len(todo)}] {chunk.paper_id}#{chunk.chunk_index}: {len(items)} claims", flush=True)
                time.sleep(args.sleep)

    report(cache, chunks)
    write_graph(cache)


if __name__ == "__main__":
    main()
