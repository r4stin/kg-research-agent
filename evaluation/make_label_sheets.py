# evaluation/make_label_sheets.py
"""
Create blind sheets for hand labelling from the judged outputs.

Usage:  python -m evaluation.make_label_sheets [--n 40] [--seed 13] [--force]
Writes: evaluation/labels/answers_to_label.csv
        evaluation/labels/pairs_to_label.csv
        evaluation/labels/key.json
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from evaluation.check_gold import load_questions

RESULTS = Path("evaluation/results")
LABELS = Path("evaluation/labels")


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sample_balanced(items: list, group_of, n: int, rng: random.Random) -> list:
    """Sample n items, taking turns between groups."""
    groups = defaultdict(list)
    for item in items:
        groups[group_of(item)].append(item)
    for members in groups.values():
        rng.shuffle(members)
    picked, names = [], sorted(groups)
    while len(picked) < n and any(groups[g] for g in names):
        for g in names:
            if groups[g] and len(picked) < n:
                picked.append(groups[g].pop())
    rng.shuffle(picked)
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--force", action="store_true", help="overwrite existing sheets")
    args = ap.parse_args()

    targets = [LABELS / "answers_to_label.csv", LABELS / "pairs_to_label.csv", LABELS / "key.json"]
    if any(t.exists() for t in targets) and not args.force:
        raise SystemExit("Label sheets already exist; use --force to overwrite them.")

    rng = random.Random(args.seed)
    questions = {q["id"]: q for q in load_questions()}
    outputs = {(r["run"], r["id"], r["config"]): r for r in read_jsonl(RESULTS / "outputs.jsonl")}
    judged = read_jsonl(RESULTS / "judgements.jsonl")

    answers = [j for j in judged if j["status"] == "answered"]
    answers = sample_balanced(answers, lambda j: (j["config"], j["answerable"]), args.n, rng)

    pairs = [(j, n) for j in judged for n in range(len(j["citations"]))]
    pairs = sample_balanced(pairs, lambda p: p[0]["config"], args.n, rng)

    LABELS.mkdir(parents=True, exist_ok=True)
    key = {}
    with targets[0].open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item_id", "question", "reference_answer", "answer", "human_label", "human_declined"])
        for n, j in enumerate(answers, start=1):
            item_id = f"A{n:02d}"
            q = questions[j["id"]]
            w.writerow([item_id, q["question"], q["reference_answer"],
                        outputs[(j["run"], j["id"], j["config"])]["answer"], "", ""])
            key[item_id] = {"run": j["run"], "id": j["id"], "config": j["config"]}
    with targets[1].open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item_id", "claim", "evidence_sentence", "human_supported"])
        for n, (j, c) in enumerate(pairs, start=1):
            item_id = f"P{n:02d}"
            cit = j["citations"][c]
            w.writerow([item_id, cit["claim"], cit["evidence_sentence"], ""])
            key[item_id] = {"run": j["run"], "id": j["id"], "config": j["config"], "citation": c}
    targets[2].write_text(json.dumps(key, indent=1) + "\n")
    print(f"Wrote {len(answers)} answers and {len(pairs)} claim-evidence pairs to {LABELS}/")


if __name__ == "__main__":
    main()
