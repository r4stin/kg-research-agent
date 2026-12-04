# evaluation/judge.py
"""
Judge the saved outputs: answer correctness, declining, citation support
(LLM judge) and verbatim quote check. Appends to
evaluation/results/judgements.jsonl.

Usage:
  python -m evaluation.judge --dry-run
  python -m evaluation.judge
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

from evaluation.check_gold import load_chunks, load_questions, norm
from src.config import GOOGLE_API_KEY, JUDGE_API_KEY, JUDGE_BASE_URL, JUDGE_MODEL

OUTPUTS = Path("evaluation/results/outputs.jsonl")
JUDGEMENTS = Path("evaluation/results/judgements.jsonl")

ANSWER_PROMPT = """You are grading an answer to a question about a set of research papers.

Question:
{question}

Reference answer (written by a human from the papers):
{reference}

Answer to grade:
{answer}

Decide two things.

1. "declined": true if the answer to grade refuses to answer, says it does not know, or says the
   available evidence is insufficient, AND does not go on to give an actual answer. Otherwise false.

2. "label":
   - "correct": every key fact of the reference answer is present, and nothing contradicts it.
     Extra correct detail and different wording are fine.
   - "partial": at least one key fact of the reference answer is present, but another is missing
     or wrong.
   - "incorrect": no key fact of the reference answer is present, or the answer contradicts it,
     or the answer was declined.
   If the reference answer says the question is not answerable from the papers, use "correct"
   when the answer declines and "incorrect" when it gives an answer.

Reply with JSON only, no other text:
{{"declined": true or false, "label": "correct" or "partial" or "incorrect", "reason": "<one short sentence>"}}"""

CITATION_PROMPT = """You are checking citations. Each item has a CLAIM and one EVIDENCE sentence quoted from a paper.

For each item decide "supported": true if the evidence sentence, read on its own, states or directly
implies the claim; false if the claim says more than the sentence, says something different, or the
sentence is unrelated. Do not use outside knowledge.

Items:
{items}

Reply with JSON only, no other text, one entry per item, in the same order:
{{"items": [{{"n": 1, "supported": true or false}}, ...]}}"""


def complete(prompt: str) -> str:
    """One judge call."""
    if JUDGE_BASE_URL:
        import httpx

        headers = {"Authorization": f"Bearer {JUDGE_API_KEY}"} if JUDGE_API_KEY else {}
        parts = []
        with httpx.stream(
            "POST",
            JUDGE_BASE_URL.rstrip("/") + "/chat/completions",
            headers=headers,
            json={"model": JUDGE_MODEL, "temperature": 0, "seed": 0, "stream": True,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=httpx.Timeout(600, connect=30),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                choices = json.loads(line[6:]).get("choices") or []
                if choices:
                    parts.append(choices[0].get("delta", {}).get("content") or "")
        return "".join(parts)

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=GOOGLE_API_KEY, http_options=types.HttpOptions(timeout=120_000))
    response = client.models.generate_content(model=JUDGE_MODEL.replace("models/", ""), contents=prompt)
    return response.text or ""


def parse_json(text: str) -> dict:
    """Parse the first {...} block of the reply."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError(f"no JSON in judge reply: {text[:120]!r}")
    return json.loads(match.group(0))


def call_judge(prompt: str, attempts: int, sleep: float, counter: List[int]) -> dict:
    last: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        counter[0] += 1
        try:
            parsed = parse_json(complete(prompt))
            time.sleep(sleep)
            return parsed
        except Exception as e:
            last = e
            time.sleep(30 * attempt)
    raise last


def judge_answer(question: str, reference: str, answer: str, **kw) -> dict:
    out = call_judge(ANSWER_PROMPT.format(question=question, reference=reference, answer=answer), **kw)
    label = str(out.get("label", "")).lower()
    if label not in {"correct", "partial", "incorrect"}:
        raise ValueError(f"unexpected label {label!r}")
    return {"declined": bool(out.get("declined")), "label": label, "reason": str(out.get("reason", ""))}


def judge_citations(pairs: List[dict], **kw) -> List[bool]:
    listing = "\n\n".join(f"{n}. CLAIM: {p['claim']}\n   EVIDENCE: {p['evidence_sentence']}"
                          for n, p in enumerate(pairs, start=1))
    out = call_judge(CITATION_PROMPT.format(items=listing), **kw)
    verdicts = {int(i["n"]): bool(i["supported"]) for i in out.get("items", [])}
    if set(verdicts) != set(range(1, len(pairs) + 1)):
        raise ValueError("judge did not return one verdict per citation")
    return [verdicts[n] for n in range(1, len(pairs) + 1)]


def key(r: dict) -> tuple:
    return (r["run"], r["id"], r["config"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default=str(OUTPUTS))
    ap.add_argument("--judgements", default=str(JUDGEMENTS))
    ap.add_argument("--sleep", type=float, default=4.0)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    outputs = [json.loads(line) for line in Path(args.outputs).read_text().splitlines() if line.strip()]
    questions = {q["id"]: q for q in load_questions()}
    jpath = Path(args.judgements)
    done = {key(json.loads(line)) for line in jpath.read_text().splitlines()} if jpath.exists() else set()
    todo = [r for r in outputs if key(r) not in done]

    n_answer = sum(r["status"] == "answered" for r in todo)
    n_cite = sum(bool(r.get("cited")) for r in todo)
    print(f"Judge: {JUDGE_MODEL} | outputs: {len(outputs)} | to judge: {len(todo)} | "
          f"judge calls needed: {n_answer} answer + {n_cite} citation = {n_answer + n_cite}")
    if args.dry_run or not todo:
        return

    chunk_text = {(p, i): t for p, lst in load_chunks().items() for i, t in lst}
    counter = [0]
    kw = {"attempts": args.attempts, "sleep": args.sleep, "counter": counter}
    with jpath.open("a") as fh:
        for n, r in enumerate(tqdm(todo, desc="judging", unit="answer"), start=1):
            q = questions[r["id"]]
            try:
                if r["status"] == "declined_at_planner":
                    verdict = {"declined": True, "label": "incorrect" if q["answerable"] else "correct",
                               "reason": "planner returned no tasks (no judge call)"}
                else:
                    verdict = judge_answer(q["question"], q["reference_answer"], r["answer"], **kw)
                cited = r.get("cited") or []
                supported = judge_citations(cited, **kw) if cited else []
            except Exception as e:
                tqdm.write(f"[{n}/{len(todo)}] {key(r)} FAILED: {str(e)[:120]}")
                continue
            citations = [
                {"claim": c["claim"], "evidence_sentence": c["evidence_sentence"],
                 "paper_id": c["paper_id"], "chunk_index": c["chunk_index"], "supported": s,
                 "verbatim": norm(c["evidence_sentence"]) in chunk_text.get((c["paper_id"], c["chunk_index"]), "")}
                for c, s in zip(cited, supported)
            ]
            rec = {"run": r["run"], "id": r["id"], "config": r["config"], "type": r["type"],
                   "answerable": q["answerable"], "status": r["status"], **verdict,
                   "citations": citations, "judge": JUDGE_MODEL}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            tqdm.write(f"[{n}/{len(todo)}] {key(r)}: {verdict['label']}, declined={verdict['declined']}, "
                       f"citations supported {sum(supported)}/{len(supported)}")
    print(f"Judge calls made (including retries): {counter[0]}")


if __name__ == "__main__":
    main()
