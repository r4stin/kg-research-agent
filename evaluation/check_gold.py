# evaluation/check_gold.py
"""
Check the question file and turn gold quotes into gold chunk ids.

Each answerable question lists the FACTS needed for its answer. Each fact
has one or more verbatim quotes from a paper (alternatives: the same fact
may be stated in several places). A chunk is a gold chunk for a fact if it
contains one of that fact's quotes in full.

Quotes are matched after removing everything except letters and digits,
because PDF text extraction breaks lines and hyphenates words.

Usage:  python -m evaluation.check_gold [path/to/questions.jsonl]
Exit code 1 if any quote is not found in any chunk or is too long.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import chromadb

from src.config import CHROMA_COLLECTION, CHROMA_DB_PATH

MAX_QUOTE_CHARS = 200  # = chunk overlap, so a quote always fits inside one chunk


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def load_chunks():
    col = chromadb.PersistentClient(path=CHROMA_DB_PATH).get_collection(CHROMA_COLLECTION)
    got = col.get(include=["documents", "metadatas"])
    by_paper = defaultdict(list)
    for doc, meta in zip(got["documents"], got["metadatas"]):
        by_paper[meta["paper_id"]].append((meta["chunk_index"], norm(doc)))
    return by_paper


def gold_chunks_for_fact(fact: dict, chunks) -> set:
    """All (paper_id, chunk_index) that contain any quote of this fact."""
    found = set()
    for p in fact["passages"]:
        q = norm(p["quote"])
        found |= {(p["paper_id"], idx) for idx, text in chunks[p["paper_id"]] if q in text}
    return found


def main(path: str) -> int:
    chunks = load_chunks()
    questions = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    problems = 0
    per_paper = Counter()

    for q in questions:
        if not q["answerable"]:
            print(f"{q['id']}  {q['type']:<22} (no gold passages)")
            continue
        parts = []
        for fact in q["gold"]:
            for p in fact["passages"]:
                hits = [i for i, t in chunks[p["paper_id"]] if norm(p["quote"]) in t]
                if not hits:
                    problems += 1
                    print(f"  !! {q['id']}: quote not found in {p['paper_id']}: {p['quote'][:70]!r}")
                if len(p["quote"]) > MAX_QUOTE_CHARS:
                    problems += 1
                    print(f"  !! {q['id']}: quote longer than {MAX_QUOTE_CHARS} chars")
            gold = sorted(gold_chunks_for_fact(fact, chunks))
            per_paper.update({pid for pid, _ in gold})
            parts.append(f"{fact['fact']}: " + ", ".join(f"{pid}#{i}" for pid, i in gold))
        print(f"{q['id']}  {q['type']:<22} " + " | ".join(parts))

    print(f"\n{len(questions)} questions; by type: {dict(Counter(q['type'] for q in questions))}")
    print(f"answerable questions touching each paper: {dict(per_paper)}")
    print("problems:", problems)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "evaluation/questions.draft.jsonl"))
