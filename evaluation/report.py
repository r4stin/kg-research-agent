# evaluation/report.py
"""
Aggregate judged outputs into mean and standard deviation over runs.

Usage:  python -m evaluation.report
Reads:  evaluation/results/outputs.jsonl, judgements.jsonl, retrieval_summary.json, agreement.json
Writes: evaluation/results/results.json, evaluation/results/results.md
"""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Callable, List, Optional

from evaluation.check_gold import gold_for_question, load_chunks, load_questions

RESULTS = Path("evaluation/results")
CONFIGS = ["llm_only", "pipeline", "pipeline_kg"]
RANK = {"incorrect": 0, "partial": 1, "correct": 2}


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rate(items: list, pred: Callable) -> Optional[float]:
    return sum(map(pred, items)) / len(items) if items else None


def mean_std(values: List[Optional[float]]) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "std": None, "n_runs": 0}
    return {"mean": round(mean(values), 4),
            "std": round(stdev(values), 4) if len(values) > 1 else None,
            "n_runs": len(values)}


def run_metrics(js: list) -> dict:
    """Metrics for one configuration in one run."""
    answerable = [j for j in js if j["answerable"]]
    unanswerable = [j for j in js if not j["answerable"]]
    cites = [c for j in js for c in j["citations"]]
    return {
        "correct": rate(answerable, lambda j: j["label"] == "correct"),
        "correct_or_partial": rate(answerable, lambda j: j["label"] != "incorrect"),
        "declined_unanswerable": rate(unanswerable, lambda j: j["declined"]),
        "declined_answerable": rate(answerable, lambda j: j["declined"]),
        "answers_with_citation": rate(js, lambda j: bool(j["citations"])),
        "citations_per_answer": len(cites) / len(js) if js else None,
        "citation_supported": rate(cites, lambda c: c["supported"]),
        "citation_verbatim": rate(cites, lambda c: c["verbatim"]),
    }


def fmt(ms: dict, pct: bool = True) -> str:
    if ms["mean"] is None:
        return "n/a"
    scale = 100 if pct else 1
    std = "" if ms["std"] is None else f" ± {ms['std'] * scale:.1f}"
    return f"{ms['mean'] * scale:.1f}{std}"


def main() -> None:
    judged = read_jsonl(RESULTS / "judgements.jsonl")
    outputs = read_jsonl(RESULTS / "outputs.jsonl")
    questions = {q["id"]: q for q in load_questions()}
    runs = sorted({j["run"] for j in judged})

    by = defaultdict(list)
    for j in judged:
        by[(j["config"], j["run"])].append(j)

    result = {"n_questions": len(questions), "runs": runs,
              "judged_per_config_and_run": {f"{c}/run{r}": len(by[(c, r)]) for c in CONFIGS for r in runs},
              "overall": {}, "correct_by_type": {}}
    for c in CONFIGS:
        per_run = [run_metrics(by[(c, r)]) for r in runs if by[(c, r)]]
        result["overall"][c] = {m: mean_std([p[m] for p in per_run]) for m in (per_run[0] if per_run else {})}
        types = sorted({q["type"] for q in questions.values() if q["answerable"]})
        result["correct_by_type"][c] = {
            t: mean_std([rate([j for j in by[(c, r)] if j["type"] == t], lambda j: j["label"] == "correct")
                         for r in runs])
            for t in types
        }

    # paired comparison: same run and question, graph off vs on
    label = {(j["run"], j["id"], j["config"]): j["label"] for j in judged if j["answerable"]}
    pairs = [(label[(r, i, "pipeline")], label[(r, i, "pipeline_kg")])
             for (r, i, c) in label if c == "pipeline" and (r, i, "pipeline_kg") in label]
    result["paired_pipeline_vs_pipeline_kg"] = {
        "n_pairs": len(pairs),
        "kg_better": sum(RANK[b] > RANK[a] for a, b in pairs),
        "same": sum(RANK[b] == RANK[a] for a, b in pairs),
        "kg_worse": sum(RANK[b] < RANK[a] for a, b in pairs),
    }

    # facts covered by the retrieved chunks (planner query) and after adding graph evidence
    chunks = load_chunks()
    cover = defaultdict(lambda: defaultdict(list))
    for o in outputs:
        q = questions[o["id"]]
        if o["config"] != "pipeline_kg" or not q["answerable"]:
            continue
        golds = gold_for_question(q, chunks)
        vec = {tuple(x) for x in o["retrieved"]}
        kg = vec | {(g["paper_id"], g["chunk_index"]) for g in o["graph_evidence"]}
        for name, got in (("vector_top5", vec), ("vector_top5_plus_graph", kg)):
            cover[name][o["run"]].append(sum(bool(got & g) for g in golds) / len(golds))
            cover[name + "_all_facts"][o["run"]].append(float(all(got & g for g in golds)))
    result["fact_coverage_planner_query"] = {
        name: mean_std([mean(v) for v in per_run.values()]) for name, per_run in sorted(cover.items())
    }

    for extra in ("retrieval_summary", "agreement"):
        path = RESULTS / f"{extra}.json"
        if path.exists():
            result[extra] = json.loads(path.read_text())

    (RESULTS / "results.json").write_text(json.dumps(result, indent=2) + "\n")

    rows = [("Correct (answerable)", "correct"), ("Correct or partial (answerable)", "correct_or_partial"),
            ("Declined (unanswerable)", "declined_unanswerable"), ("Declined (answerable)", "declined_answerable"),
            ("Answers with a citation", "answers_with_citation"),
            ("Cited evidence supports claim", "citation_supported"),
            ("Cited evidence is verbatim", "citation_verbatim")]
    lines = [f"Runs: {len(runs)}. Values are mean ± standard deviation over runs, in %.", "",
             "| Metric | " + " | ".join(CONFIGS) + " |", "|---|" + "---|" * len(CONFIGS)]
    for title, m in rows:
        lines.append(f"| {title} | " + " | ".join(
            fmt(result["overall"][c][m]) if result["overall"][c] else "n/a" for c in CONFIGS) + " |")
    lines += ["", "| Correct by question type | " + " | ".join(CONFIGS) + " |", "|---|" + "---|" * len(CONFIGS)]
    for t in sorted(next(iter(result["correct_by_type"].values()))):
        lines.append(f"| {t} | " + " | ".join(fmt(result["correct_by_type"][c][t]) for c in CONFIGS) + " |")
    p = result["paired_pipeline_vs_pipeline_kg"]
    lines += ["", f"Paired comparison over {p['n_pairs']} question-runs: graph better {p['kg_better']}, "
                  f"same {p['same']}, graph worse {p['kg_worse']}."]
    fc = result["fact_coverage_planner_query"]
    if fc:
        lines += ["", "| Facts covered (planner query) | mean ± std, % |", "|---|---|"]
        lines += [f"| {name} | {fmt(ms)} |" for name, ms in fc.items()]
    (RESULTS / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
