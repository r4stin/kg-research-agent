# evaluation/retrieval_eval.py
"""
Retrieval evaluation: Recall@k, AllFacts@k and MRR@10 against the gold chunks.

Usage:  python -m evaluation.retrieval_eval
Writes: evaluation/results/retrieval_per_question.csv
        evaluation/results/retrieval_summary.json
"""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from evaluation.check_gold import gold_for_question, load_chunks, load_questions
from src.config import CHROMA_COLLECTION, EMBEDDING_MODEL
from src.tools.vector_search import vector_search

KS = [1, 3, 5, 10]
MAX_K = max(KS)
OUT = Path("evaluation/results")


def recall_at_k(ranked: list, fact_golds: list, k: int) -> float:
    top = set(ranked[:k])
    return sum(bool(top & gold) for gold in fact_golds) / len(fact_golds)


def all_facts_at_k(ranked: list, fact_golds: list, k: int) -> float:
    top = set(ranked[:k])
    return float(all(top & gold for gold in fact_golds))


def reciprocal_rank(ranked: list, fact_golds: list, k: int = MAX_K) -> float:
    any_gold = set().union(*fact_golds)
    for rank, chunk in enumerate(ranked[:k], start=1):
        if chunk in any_gold:
            return 1.0 / rank
    return 0.0


def score_ranking(ranked: list, fact_golds: list) -> dict:
    row = {}
    for k in KS:
        row[f"recall@{k}"] = recall_at_k(ranked, fact_golds, k)
        row[f"all_facts@{k}"] = all_facts_at_k(ranked, fact_golds, k)
    row[f"mrr@{MAX_K}"] = reciprocal_rank(ranked, fact_golds)
    return row


def summarise(rows: list) -> dict:
    metrics = [m for m in rows[0] if "@" in m]
    return {"n_questions": len(rows), **{m: round(mean(r[m] for r in rows), 4) for m in metrics}}


def main() -> None:
    chunks = load_chunks()
    questions = [q for q in load_questions() if q["answerable"]]

    rows = []
    for q in questions:
        hits = vector_search(q["question"], k=MAX_K)
        ranked = [(h["paper_id"], h["chunk_index"]) for h in hits]
        fact_golds = gold_for_question(q, chunks)
        rows.append({
            "id": q["id"], "type": q["type"], "n_facts": len(fact_golds),
            **score_ranking(ranked, fact_golds),
            "top10": " ".join(f"{p}#{i}" for p, i in ranked),
        })

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    summary = {
        "embedding_model": EMBEDDING_MODEL,
        "collection": CHROMA_COLLECTION,
        "corpus_chunks": sum(len(v) for v in chunks.values()),
        "query": "raw question text",
        "all": summarise(rows),
        "by_type": {t: summarise(rs) for t, rs in sorted(by_type.items())},
    }

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "retrieval_per_question.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "retrieval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    cols = ["recall@1", "recall@3", "recall@5", "recall@10", "all_facts@5", "mrr@10"]
    print(f"{'':<16}{'n':>3}  " + "  ".join(f"{c:>11}" for c in cols))
    for name, s in [("ALL", summary["all"])] + list(summary["by_type"].items()):
        print(f"{name:<16}{s['n_questions']:>3}  " + "  ".join(f"{s[c]:>11.3f}" for c in cols))


if __name__ == "__main__":
    main()
