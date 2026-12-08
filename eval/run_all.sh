#!/usr/bin/env bash
# Run every agent on both held-out splits: base model with the training prompt, base model
# prompted with format and examples, and with the LoRA adapter; then write eval/RESULTS.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
for split in valid_unseen valid_seen; do
  for task in classifier planner decomposer; do
    $PY eval/run_eval.py --task "$task" --split "$split"
  done
done
$PY eval/make_table.py
