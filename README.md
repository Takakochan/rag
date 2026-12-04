# RAG against the machine — Q&A over the vLLM codebase

A retrieval-augmented generation (RAG) system that answers questions about the
[vLLM](https://github.com/vllm-project/vllm) repository (v0.10.1), built as a
project at [Codam](https://www.codam.nl/) (42 Network).

It splits the vLLM code and docs into chunks, indexes them with BM25, finds the
chunks that match a question, and lets a small local model (Qwen3-0.6B) answer
**using only those chunks**. If the context does not contain the answer, the
model is told to say *"I don't know."*

## Status (December 2026)

| Part | Status |
|---|---|
| Chunking (Python and Markdown) | ✅ done |
| BM25 index and search (tantivy) | ✅ done |
| Search over a question set → JSON | ✅ done (valid for the grader) |
| Answer generation over a question set → JSON | ✅ done |
| CLI with Python Fire | ✅ `index`, `search`, `search_dataset`, `answer_dataset` |
| `answer` (one question) and `evaluate` (recall@k) commands | ⬜ not yet |

## Results

Retrieval recall@5 on the public question sets, measured with the project's grader:

| Question set | recall@5 | Target |
|---|---|---|
| Documentation questions | **83%** | 80% |
| Code questions | **71%** | 50% |

Indexing finishes well within the 5-minute limit, and searching a question set
takes about 3.6 seconds (limit: 90 seconds).

## How it works

```
vLLM repo ──► chunking ──► BM25 index (tantivy)
                                 │
question ──────────────────► top-k chunks ──► Qwen3-0.6B ──► answer + sources
```

1. **Corpus** — `vllm/**/*.py`, `docs/**/*.md` and top-level `*.md` / `*.txt` files.
2. **Chunking** (`src/chunkers/own.py`) — each chunk keeps its file path and exact
   character offsets, because the evaluation compares offsets.
   - **Python**: split with `ast` at top-level functions and classes, so a chunk is
     usually one complete function or class. Files that do not parse fall back to
     line-based splitting.
   - **Markdown**: split at headings (headings inside YAML front matter are
     ignored). A very small section (< 200 characters) is merged into the next
     one if the result still fits.
   - Every chunk is at most 2,000 characters.
3. **Index** (`src/bm25_tantivy.py`) — BM25 with [tantivy](https://tantivy-py.readthedocs.io/en/latest/).
   The indexed text is the section title + the file path + the chunk text, so a
   question that names a file or a function can match on the path and the title too.
4. **Answer** (`src/generator.py`) — the top chunks are added to the context in
   ranking order until a 3,000-token budget is full. The system prompt tells the
   model to use only the context, not to add dates, numbers or names that are not
   in it, to copy commands and code exactly, and to say "I don't know" otherwise.
   Thinking mode is turned off (`enable_thinking=False`) for faster, cleaner output.

### Why BM25 and not embeddings?

Questions about a codebase are full of exact identifiers (function names, flags,
file names). TF-IDF-style scoring rewards words that are rare in the corpus but
frequent in a chunk, which is exactly what those identifiers are. BM25 is the
improved form of TF-IDF used by search engines such as tantivy. It runs on CPU,
needs no model download, and already reached the recall targets above.

## Case study: hallucination or not?

Asked *"When is the East Coast meetup?"*, the model answered **March 11th, 2025**,
while the retrieved README chunk only says `[2025/03]`. It looked like the model
was filling in the day from its training data.

To test this, I temporarily changed the date in the README to the 18th. The
answer switched between the 11th and the 18th from run to run, because sampling
was still enabled. After setting `do_sample=False` the output became deterministic,
but stricter prompts ("do not add details that are not in the context") did not
change the answer.

Turning on thinking mode revealed the cause: the model said it found the date
in a "community section". `grep` confirmed it: `docs/community/meetups.md` lists
*"The East Coast vLLM Meetup, March 11th 2025"*, and that chunk was part of the
context. The model was grounded after all. My assumption about what the
context contained was wrong.

**Lessons**
- When an answer looks wrong, print the exact context passed to the model first.
- Disable sampling (`do_sample=False`) before comparing prompts, so that
  differences come from the prompt and not from randomness.
- Conflicting sources (README edited to the 18th vs. `meetups.md`) make the
  answer unstable. The corpus must stay identical to the original anyway,
  since the evaluation compares character offsets.

## Speed: float32 on CPU

```python
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
```

Loading the model with `dtype=torch.float32` made generation about **3 times faster**
on CPU.

## Usage

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Put the vLLM 0.10.1
source in `data/raw/vllm-0.10.1/`.

```bash
uv sync

# 1. Build the index
uv run python -m src index --max_chunk_size 2000

# 2. Search
uv run python -m src search "How do I load a LoRA adapter?" --k 5
uv run python -m src search_dataset --dataset_path <questions.json> --k 10

# 3. Generate answers for the search results
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/<file>.json
```

The model (~1.2 GB) is downloaded on the first run. On machines with a small
home directory, set `HF_HOME` to a larger disk first.

Development: `make test`, `make lint`.

## Project layout

```
src/
  __main__.py      CLI (Python Fire)
  corpus.py        collect and read files, load a character span
  chunker.py       choose the chunker by file type
  chunkers/own.py  Python (ast) and Markdown (heading) chunkers
  chunkers/library.py  alternative chunker using semantic-text-splitter
  bm25_tantivy.py  BM25 index and search
  pipeline.py      index / search_dataset / answer_dataset
  generator.py     context building and answer generation with Qwen3-0.6B
  model.py         pydantic data models for the input and output files
tests/             pytest
dev/               small experiments with the model
```

## Next steps

- `answer` command for a single question, and `evaluate` to report recall@k from the CLI.
- Compare the library chunker (`semantic-text-splitter`) and English stemming
  against the current setup, and report how recall changes.

## Links

- tantivy-py: https://tantivy-py.readthedocs.io/en/latest/
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
- Design board (Figma): https://www.figma.com/board/VkzmhGaAI1gtpODCYOvYir/RAG?node-id=0-1&p=f&t=ZLIzT67IOOQezdpc-0


https://www.figma.com/board/VkzmhGaAI1gtpODCYOvYir/RAG?node-id=0-1&p=f&t=ZLIzT67IOOQezdpc-0


### Source
#### [libraries]

#### - tantivy-py [Document](https://tantivy-py.readthedocs.io/en/latest/)

TF-IDF（ティーエフ・アイディーエフ）は、「ある文章の中で、その単語がどれくらい重要か（特徴的か）」を数値化する計算手法です。
検索エンジン（Tantivyなどで使われるBM25の原型）や、文章のキーワード抽出、RAGのハイブリッド検索などで基礎として広く使われています。

### Huggingface snipet
https://huggingface.co/Qwen/Qwen3-0.6B


### Case study: hallucination or not?

Asked *"When is the East Coast meetup?"*, the model answered **March 11th, 2025**,
while the retrieved README chunk only says `[2025/03]`. It looked like the model
was filling in the day from its training data.

To test this, I temporarily changed the date in the README to the 18th. The
answer switched between the 11th and the 18th from run to run, because sampling
was still enabled. After setting `do_sample=False` the output became deterministic,
but stricter prompts ("do not add details that are not in the context") did not
change the answer.

Turning on thinking mode revealed the cause: the model said it found the date
in a "community section". `grep` confirmed it: `docs/community/meetups.md` lists
*"The East Coast vLLM Meetup, March 11th 2025"*, and that chunk was part of the
context. The model was grounded after all. My assumption about what the
context contained was wrong.

**Lessons**
- When an answer looks wrong, print the exact context passed to the model first.
- Disable sampling (`do_sample=False`) before comparing prompts, so that
  differences come from the prompt and not from randomness.
- Conflicting sources (README edited to the 18th vs. `meetups.md`) make the
  answer unstable. The corpus must stay identical to the original anyway,
  since the evaluation compares character offsets.

### SPEED HACK
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
this parameter dtype=torch.float32 can make the generation 3 times faster!

### IDF
https://en.wikipedia.org/wiki/Tf%E2%80%93idf
短い版
For IDF, I used the Lucene variant of the formula. With the original BM25 formula, the IDF becomes negative for terms that appear in more than half of the chunks.

式も入れた版
IDF. I used the Lucene variant of the BM25 IDF:
IDF(t) = ln( (N − df(t) + 0.5) / (df(t) + 0.5) + 1 )
where N is the number of chunks and df(t) is the number of chunks containing term t. In the original BM25 formula (without the + 1), the IDF becomes negative for terms that appear in more than half of the chunks, so matching a very common word would lower a chunk's score. The + 1 keeps the IDF positive. This is also the formula used by Elasticsearch and by bm25s (method="lucene"), which let me check my implementation against bm25s.
