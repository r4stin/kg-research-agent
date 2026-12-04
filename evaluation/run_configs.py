# evaluation/run_configs.py
"""
Run the evaluation questions through the three configurations
(llm_only, pipeline, pipeline_kg) and save the raw outputs to
evaluation/results/outputs.jsonl.

Usage:
  python -m evaluation.run_configs --dry-run
  python -m evaluation.run_configs --runs 3
  python -m evaluation.run_configs --runs 1 --only F03,U04
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

from tqdm import tqdm

from evaluation.check_gold import load_questions
from src.config import EMBEDDING_MODEL, GEMINI_MODEL, GOOGLE_API_KEY
from src.models.agent_messages import EvidenceBatch

OUT = Path("evaluation/results/outputs.jsonl")
K = 5            # chunks retrieved
GRAPH_LIMIT = 5  # graph evidence items

LLM_ONLY_PROMPT = (
    "Answer the following question concisely.\n"
    "If you do not know the answer, say that you do not know instead of guessing.\n\n"
    "Question: {question}"
)


class Budget:
    """Counts LLM calls and retries failed ones."""

    def __init__(self, sleep: float, attempts: int):
        self.calls, self.sleep, self.attempts = 0, sleep, attempts

    def call(self, fn: Callable, *args, **kwargs):
        last = None
        for attempt in range(1, self.attempts + 1):
            self.calls += 1
            try:
                result = fn(*args, **kwargs)
                time.sleep(self.sleep)
                return result
            except Exception as e:
                last = e
                time.sleep(30 * attempt)
        raise last


def llm_only(question: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=GOOGLE_API_KEY, http_options=types.HttpOptions(timeout=120_000))
    response = client.models.generate_content(
        model=GEMINI_MODEL.replace("models/", ""),
        contents=LLM_ONLY_PROMPT.format(question=question),
    )
    return (response.text or "").strip()


def _items(items) -> List[dict]:
    return [i.model_dump() for i in items]


def run_question(q: dict, run: int, budget: Budget, todo: set) -> List[dict]:
    """Return the missing output records for one question and run."""
    from src.agents.answer_agent import run_answer_agent
    from src.agents.evidence_agent import run_evidence_agent
    from src.agents.graph_agent import run_graph_expansion
    from src.agents.planner_agent import plan_question
    from src.agents.retriever_agent import run_retriever

    base = {"run": run, "id": q["id"], "type": q["type"], "question": q["question"]}
    records = []

    if "llm_only" in todo:
        answer = budget.call(llm_only, q["question"])
        records.append({**base, "config": "llm_only", "status": "answered", "answer": answer,
                        "retrieved": [], "evidence": [], "graph_evidence": [], "cited": []})

    pipeline_todo = todo & {"pipeline", "pipeline_kg"}
    if not pipeline_todo:
        return records

    tasks = budget.call(plan_question, q["question"])
    retrieval_task = next((t for t in tasks if t.task_type == "retrieval"), None)
    has_all = retrieval_task and all(any(t.task_type == kind for t in tasks) for kind in ("evidence", "answer"))
    if not has_all:
        for config in sorted(pipeline_todo):
            records.append({**base, "config": config, "status": "declined_at_planner", "answer": "",
                            "planner_tasks": [t.model_dump() for t in tasks],
                            "retrieved": [], "evidence": [], "graph_evidence": [], "cited": []})
        return records

    ctx = run_retriever(retrieval_task, k=K)
    retrieved = [[c.paper_id, c.chunk_index] for c in ctx.chunks]
    evidence = budget.call(run_evidence_agent, ctx, q["question"])
    shared = {**base, "status": "answered", "retrieval_query": retrieval_task.query, "retrieved": retrieved}

    if "pipeline" in pipeline_todo:
        final = budget.call(run_answer_agent, evidence)
        records.append({**shared, "config": "pipeline", "answer": final.answer,
                        "evidence": _items(evidence.items), "graph_evidence": [],
                        "cited": _items(final.citations)})

    if "pipeline_kg" in pipeline_todo:
        extra = run_graph_expansion(ctx, already_have=evidence.items, limit=GRAPH_LIMIT)
        both = EvidenceBatch(question=q["question"], items=evidence.items + extra)
        final = budget.call(run_answer_agent, both)
        records.append({**shared, "config": "pipeline_kg", "answer": final.answer,
                        "evidence": _items(evidence.items), "graph_evidence": _items(extra),
                        "cited": _items(final.citations)})
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", type=str, default=None, help="comma-separated question ids")
    ap.add_argument("--sleep", type=float, default=5.0, help="seconds between LLM calls")
    ap.add_argument("--attempts", type=int, default=3, help="tries per LLM call")
    ap.add_argument("--max-calls", type=int, default=None, help="stop before exceeding this many LLM calls")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=str, default=str(OUT), help="output file (use another one for trials)")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    out = Path(args.out)

    questions = load_questions()
    if args.only:
        wanted = set(args.only.split(","))
        questions = [q for q in questions if q["id"] in wanted]

    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["run"], r["id"], r["config"]))

    configs = {"llm_only", "pipeline", "pipeline_kg"}
    work = []
    for run in range(1, args.runs + 1):
        for q in questions:
            todo = {c for c in configs if (run, q["id"], c) not in done}
            if todo:
                work.append((run, q, todo))
    worst = sum(("llm_only" in t) + (2 + len(t & {"pipeline", "pipeline_kg"}) if t & {"pipeline", "pipeline_kg"} else 0)
                for _, _, t in work)
    print(f"Generator: {GEMINI_MODEL} | embeddings: {EMBEDDING_MODEL} | k={K} | graph_limit={GRAPH_LIMIT}")
    print(f"{len(work)} question-runs to do; at most {worst} LLM calls (before any retries).")
    if args.dry_run or not work:
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    budget = Budget(args.sleep, args.attempts)
    with out.open("a") as fh:
        for n, (run, q, todo) in enumerate(tqdm(work, desc="answering", unit="question"), start=1):
            if args.max_calls is not None and budget.calls + 5 > args.max_calls:
                tqdm.write(f"Stopping at {budget.calls} calls (--max-calls {args.max_calls}).")
                break
            try:
                records = run_question(q, run, budget, todo)
            except Exception as e:
                tqdm.write(f"[{n}/{len(work)}] run {run} {q['id']} FAILED: {str(e)[:150]}")
                continue
            for r in records:
                r["generator"] = GEMINI_MODEL
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            tqdm.write(f"[{n}/{len(work)}] run {run} {q['id']}: " +
                       ", ".join(f"{r['config']}={r['status']}" for r in records))
    print(f"LLM calls made (including retries): {budget.calls}")


if __name__ == "__main__":
    main()
