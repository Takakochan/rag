#!/usr/bin/env bash
# Edge-case tests for the RAG CLI: every command must fail gracefully, never with a Traceback.
# Usage (from the project root):  bash edge_tests.sh

# put at the root folder run command: bash edge_tests.sh

T=/tmp/ragtest

# --- Test input files ---------------------------------------------------------
mkdir -p "$T"
: > "$T/empty_file.json"
echo '{"rag_questions": [' > "$T/broken.json"
echo '{"foo": 1}' > "$T/wrong_schema.json"
echo '{"rag_questions": []}' > "$T/no_questions.json"

run() {
  out=$(uv run python -m src "$@" 2>&1)
  code=$?
  last=$(printf '%s\n' "$out" | tail -n 1)
  if grep -q Traceback <<< "$out"; then
    echo "❌ CRASH ($code) $* -> $last"
  else
    echo "✅ OK    ($code) $* -> $last"
  fi
}

# --- search -------------------------------------------------------------------
echo "=== search ==="
run search "" --k 5
run search "   " --k 5
run search "asdkjh qwpoe" --k 5
run search "🤖 ??? <>" --k 5
run search "lora" --k 0
run search "lora" --k -3
run search "lora" --k abc
run search "lora" --k 2.5
run search "lora" --k True
run search "lora" --k 999999
run search

# --- search_dataset / answer_dataset -------------------------------------------
echo "=== search_dataset / answer_dataset ==="
for f in nope.json "" empty_file.json broken.json wrong_schema.json no_questions.json; do
  run search_dataset --dataset_path "$T/$f" --k 5 --save_directory "$T/out"
  run answer_dataset --student_search_results_path "$T/$f" --save_directory "$T/out"
done

# --- index (may overwrite data/processed/) ------------------------------------
echo "=== index ==="
run index --max_chunk_size 0
run index --max_chunk_size -100
run index --max_chunk_size 5000
run index --max_chunk_size abc

# --- unknown command ----------------------------------------------------------
echo "=== unknown command ==="
run foo

# --- Rebuild a clean index ----------------------------------------------------
echo "=== rebuilding index (max_chunk_size 2000) ==="
uv run python -m src index --max_chunk_size 2000
