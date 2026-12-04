# Evaluation

A small benchmark for the retrieval and answer quality of the pipeline. Results are not included; running it writes them to `evaluation/results/`.

## What is in it

- **`corpus.tsv`**: the 7 papers used, with download links.
- **`questions.jsonl`**: 28 questions with reference answers and gold passages (9 single-fact, 6 numeric, 4 multi-passage, 5 two-paper, 4 unanswerable).
- **Three configurations** on the same questions:
  - `llm_only`: the generator alone, no retrieval
  - `pipeline`: retrieval → evidence extraction → answer with citations
  - `pipeline_kg`: `pipeline` plus evidence from the knowledge graph

## Metrics

| Metric | Meaning |
|---|---|
| Recall@k, MRR@10 | Whether the gold passages are among the top retrieved chunks |
| Correct / partial / incorrect | Answer compared with the reference answer, by an LLM judge |
| Declined | The system gave no answer; the right behaviour for unanswerable questions |
| Citation supported | The cited sentence backs up the claim, by the LLM judge |
| Verbatim | The cited sentence occurs word for word in its source chunk |
| Agreement | Raw agreement and Cohen's kappa between hand labels and the judge |

Answer metrics are reported as mean ± standard deviation over the runs.

## Run

Requirements: a `.venv` with `requirements.txt` installed, the PDFs from `corpus.tsv` in `data/papers/` as `<paper_id>.pdf`, Neo4j running, and `GOOGLE_API_KEY`, `GEMINI_MODEL` and `JUDGE_MODEL` in `.env`. Set `JUDGE_BASE_URL` to use an OpenAI-compatible judge endpoint such as Ollama.

```bash
./run_eval.sh
```

To validate the judge with your own labels:

```bash
python -m evaluation.make_label_sheets   # blind sheets in evaluation/labels/
python -m evaluation.agreement           # after filling them in
python -m evaluation.report
```

The LLM steps accept `--dry-run` to print the number of calls first, and continue where they stopped when run again.
