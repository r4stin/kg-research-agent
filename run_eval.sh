#!/usr/bin/env bash
# Reproduce the evaluation. Finished steps are skipped on a rerun.
# Requires: .venv, PDFs listed in evaluation/corpus.tsv in data/papers, Neo4j running, API key in .env.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
RUNS="${RUNS:-3}"

$PY -m src.tools.pdf_ingest            # index (local embeddings)
$PY -m evaluation.check_gold           # gold quotes -> gold chunks
$PY -m evaluation.retrieval_eval       # Recall@k, MRR
$PY -m src.pipelines.build_kg          # knowledge graph (LLM, cached)
$PY -m evaluation.run_configs --runs "$RUNS"   # three configurations (LLM)
$PY -m evaluation.judge                # LLM judge
if [ -f evaluation/labels/key.json ]; then $PY -m evaluation.agreement; fi
$PY -m evaluation.report               # results.json, results.md
