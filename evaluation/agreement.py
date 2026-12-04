# evaluation/agreement.py
"""
Agreement between the hand labels and the LLM judge.

Usage:  python -m evaluation.agreement
Reads:  evaluation/labels/*.csv, evaluation/labels/key.json, evaluation/results/judgements.jsonl
Writes: evaluation/results/agreement.json
"""
import csv
import json
from collections import Counter
from pathlib import Path
from typing import List, Optional

RESULTS = Path("evaluation/results")
LABELS = Path("evaluation/labels")
YES, NO = {"yes", "y", "true", "1"}, {"no", "n", "false", "0"}


def cohen_kappa(a: List, b: List) -> Optional[float]:
    """Cohen's kappa for two label lists; None if undefined (expected agreement is 1)."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    count_a, count_b = Counter(a), Counter(b)
    expected = sum(count_a[c] * count_b[c] for c in set(a) | set(b)) / (n * n)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def summarise(human: List, judge: List) -> dict:
    if not human:
        return {"n": 0}
    kappa = cohen_kappa(human, judge)
    return {
        "n": len(human),
        "raw_agreement": round(sum(h == j for h, j in zip(human, judge)) / len(human), 4),
        "cohen_kappa": None if kappa is None else round(kappa, 4),
        "confusion_human_vs_judge": {f"{h} / {j}": c for (h, j), c in sorted(Counter(zip(human, judge)).items())},
    }


def yes_no(value: str) -> Optional[bool]:
    v = value.strip().lower()
    return True if v in YES else False if v in NO else None


def main() -> None:
    key = json.loads((LABELS / "key.json").read_text())
    judged = {(j["run"], j["id"], j["config"]): j
              for j in map(json.loads, (RESULTS / "judgements.jsonl").read_text().splitlines())}

    labels, declined, supported = ([], []), ([], []), ([], [])
    with (LABELS / "answers_to_label.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            k = key[row["item_id"]]
            j = judged[(k["run"], k["id"], k["config"])]
            label = row["human_label"].strip().lower()
            if label in {"correct", "partial", "incorrect"}:
                labels[0].append(label)
                labels[1].append(j["label"])
            d = yes_no(row["human_declined"])
            if d is not None:
                declined[0].append(d)
                declined[1].append(j["declined"])
    with (LABELS / "pairs_to_label.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            k = key[row["item_id"]]
            j = judged[(k["run"], k["id"], k["config"])]
            s = yes_no(row["human_supported"])
            if s is not None:
                supported[0].append(s)
                supported[1].append(j["citations"][k["citation"]]["supported"])

    result = {
        "answer_label": summarise(*labels),
        "answer_declined": summarise(*declined),
        "citation_supported": summarise(*supported),
    }
    (RESULTS / "agreement.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, r in result.items():
        print(f"{name:<20} n={r['n']:<3} raw agreement={r.get('raw_agreement')}  kappa={r.get('cohen_kappa')}")


if __name__ == "__main__":
    main()
