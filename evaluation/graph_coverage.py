# evaluation/graph_coverage.py
"""
Share of needed facts covered by vector search (top 5) and by vector search
plus graph expansion, using the raw question as query. No LLM.

Usage:  python -m evaluation.graph_coverage
Writes: evaluation/results/graph_coverage.json
"""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from evaluation.check_gold import gold_for_question, load_chunks, load_questions
from src.kg.kg_client import Neo4jClient
from src.tools.vector_search import vector_search

K, GRAPH_LIMIT = 5, 5


def main() -> None:
    chunks = load_chunks()
    client = Neo4jClient()
    rows = defaultdict(list)
    per_question = []
    for q in load_questions():
        if not q["answerable"]:
            continue
        golds = gold_for_question(q, chunks)
        vec = {(h["paper_id"], h["chunk_index"]) for h in vector_search(q["question"], k=K)}
        extra = client.related_evidence(sorted(vec), limit=GRAPH_LIMIT)
        both = vec | {(e.paper_id, e.chunk_index) for e in extra}
        row = {
            "facts_vector": sum(bool(vec & g) for g in golds) / len(golds),
            "facts_vector_graph": sum(bool(both & g) for g in golds) / len(golds),
            "all_facts_vector": float(all(vec & g for g in golds)),
            "all_facts_vector_graph": float(all(both & g for g in golds)),
        }
        rows[q["type"]].append(row)
        per_question.append({"id": q["id"], "type": q["type"], **row,
                             "graph_items": [[e.paper_id, e.chunk_index, e.entities] for e in extra]})
    client.close()

    def avg(rs):
        return {"n_questions": len(rs), **{m: round(mean(r[m] for r in rs), 4) for m in rs[0]}}

    summary = {"k": K, "graph_limit": GRAPH_LIMIT,
               "all": avg([r for rs in rows.values() for r in rs]),
               "by_type": {t: avg(rs) for t, rs in sorted(rows.items())},
               "per_question": per_question}
    Path("evaluation/results/graph_coverage.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"{'type':<15}{'n':>3}{'facts vec':>11}{'+graph':>9}{'all vec':>10}{'+graph':>9}")
    for t, s in [("ALL", summary["all"])] + list(summary["by_type"].items()):
        print(f"{t:<15}{s['n_questions']:>3}{s['facts_vector']:>11.3f}{s['facts_vector_graph']:>9.3f}"
              f"{s['all_facts_vector']:>10.3f}{s['all_facts_vector_graph']:>9.3f}")


if __name__ == "__main__":
    main()
