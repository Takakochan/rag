T=/tmp/ragtest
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

for f in nope.json "" empty_file.json broken.json wrong_schema.json no_questions.json; do
  run search_dataset --dataset_path "$T/$f" --k 5 --save_directory "$T/out"
  run answer_dataset --student_search_results_path "$T/$f" --save_directory "$T/out"
done

run index --max_chunk_size 0
run index --max_chunk_size -100
run index --max_chunk_size 5000
run index --max_chunk_size abc
run foo
