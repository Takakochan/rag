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
| BM25 index and search (from-scratch, `src/retreaval/`) | ✅ done, in production |
| Search over a question set → JSON | ✅ done (valid for the grader) |
| Answer generation over a question set → JSON | ✅ done |
| CLI with Python Fire | ✅ `index`, `search`, `search_dataset`, `answer_dataset` |
| `answer` (one question) and `evaluate` (recall@k) commands | ⬜ not yet |

The BM25 ranking itself (IDF, term weights, scoring loop) was written from
scratch in `src/retreaval/` rather than using the `tantivy` library, as a way
to understand the algorithm rather than just call it. The old `tantivy`-backed
implementation (`src/bm25_tantivy.py`) is still in the repo but is no longer
used by the pipeline.

## Results

Retrieval recall@5 on the public question sets, measured with the project's
official grader (`moulinette`):

| Question set | recall@5 | Target |
|---|---|---|
| Documentation questions | **82.0%** | 80% |
| Code questions | **84.8%** | 50% |

Indexing 976 files into 12,443 chunks takes about 6.7 seconds (limit: 5
minutes). Searching the ~200 public questions takes about 15 seconds total
(limit: 90 seconds) — see the caching note below for why this wasn't always
true.

### Tokenizer experiment: making code identifiers searchable

Early on, the from-scratch BM25 tokenized everything the same way: lowercase,
whole words. That is fine for prose, but it misses most of a codebase's
vocabulary — a question like *"How does `FusedMoEActivationFormat` work?"*
can only match a chunk containing that exact literal identifier, never a
chunk that happens to describe "fused", "activation", or "format" in
isolation. A query for `fused_batched_moe` has the same problem.

**What I tried, in order:**

1. **Split tokenizer everywhere.** Split snake_case (`.split("_")`) and
   camelCase (regex lookaround:
   `(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])`) for *all* text, docs
   included. Code recall went up, but docs recall dropped — splitting
   ordinary English words that happen to contain capitals, or chunk titles,
   adds noise that doesn't help natural-language questions.

2. **"Hybrid A": tokenize by chunk kind, union at query time.** At indexing
   time, a chunk is tokenized with the split tokenizer if it's a code chunk
   (`ChunkKind.CODE`) and the plain tokenizer if it's a docs chunk. Since
   which kind a *question* is about isn't known ahead of retrieval, the
   query is tokenized both ways and the token lists are unioned (with
   `dict.fromkeys` to dedupe), then searched against one shared BM25 index.
   This is what shipped (`src/retreaval/tokenize.py`).

3. **"Hybrid B": split the query by chunk kind too**, i.e. only compare
   split-query-tokens against code chunks and plain-query-tokens against
   docs chunks, instead of unioning everything into one bag. Measured worse:
   docs recall fell to 79.0%, under the 80% target. Reverted in favor of
   Hybrid A.

4. **Separate retrieval pools (docs-only vs. code-only), with the query
   routed by its top BM25 score.** The idea was to stop code and docs chunks
   from competing directly, since the vLLM corpus has roughly 11,394 code
   chunks against 1,049 docs chunks (~11:1) and splitting inflates the code
   side's matchable vocabulary further — any raw score comparison favors
   code. Tried score-based routing: docs recall collapsed to 47.0%, because
   score scales aren't comparable across differently-sized/differently-
   tokenized corpora. Tried a lexical/surface classifier (camelCase or
   underscore presence in the question) instead of a score-based one: still
   unreliable, partly because "vLLM" itself matches the camelCase pattern
   and appears in almost every question. Also, whenever such a classifier
   misroutes a code question to the docs-only pool (or vice versa), that
   question loses access to the other pool's chunks entirely — a
   classification mistake becomes a retrieval miss, not just a ranking
   change. None of these beat Hybrid A, so pool separation was abandoned.

**Why Hybrid A is enough:** unioning both tokenizations at query time means
a question never has to be classified at all — every query token that
*could* match either representation gets a chance to, and the kind-aware
chunk tokenization still keeps code identifiers searchable by their parts.
The corpus-imbalance problem that broke pool separation never comes up,
because docs and code chunks are never compared as separate populations.

### Tantivy vs. from-scratch BM25: how much does tokenization matter?

Both backends in this repo (`src/bm25_tantivy.py`, kept but unused, and
`src/retreaval/`) index the exact same text per chunk (`title + file_path +
body`) and use the same Lucene-style BM25 IDF. The main difference between
them is tokenization. They are not identical otherwise: tantivy uses its
default `k1=1.2` (mine uses `k1=1.5`, both use `b=0.75`), and tantivy stores
document lengths approximately. All numbers are from the official grader:

| Backend | Docs recall@5 | Code recall@5 |
|---|---|---|
| tantivy (default tokenizer) | 83.0% | 70.7% |
| From-scratch BM25, hybrid tokenizer (shipped) | 82.0% | **84.8%** |
| From-scratch BM25, plain tokenizer only (no hybrid) | **84.0%** | 58.6% |

- **Most of the gap on code questions comes from tokenization.** The two
  backends see the same text with very similar scoring, and the large swings
  in code recall line up with how identifiers are split. To check that `k1`
  plays no real part, the next step is to rerun the from-scratch version with
  `k1=1.2`.
- **tantivy's default tokenizer already splits snake_case, but not
  camelCase.** Checked directly against a live tantivy index: it treats `_`
  as a word boundary (`max_model_len` → `max`/`model`/`len`), which is likely
  why it reaches 70.7% on code questions with no custom tokenizer, while my
  plain `\w+` tokenizer keeps `max_model_len` whole and gets 58.6%. tantivy
  indexes `FusedMoEActivationFormat` as a single lowercase token. Splitting
  camelCase, tokenizing by chunk kind and matching each query both ways
  together bring code recall up to 84.8%.
- **Without the hybrid tokenizer, from-scratch BM25 is slightly better on
  docs** (84.0% vs. 83.0% for tantivy), at the cost of much lower code recall
  (58.6% vs. 70.7%). The docs chunks are tokenized the same way (plain) in
  both from-scratch variants, so the 2-point docs drop with the hybrid
  tokenizer comes from the shared index changing around them: the extra
  split tokens in every query, and code chunks that now share more words
  (`model`, `len`, ...) with documentation questions, which also changes the
  IDF of those words.
- **Trade-off I accepted:** with the hybrid tokenizer, docs recall goes down
  by 2 points (84.0% → 82.0%, still above the 80% target) and code recall
  goes up by 26 points (58.6% → 84.8%). The grader reports docs and code
  separately, so this trade-off is visible directly in its output.

## How it works

```
vLLM repo ──► chunking ──► BM25 index (from scratch, src/retreaval/)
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
3. **Index** (`src/retreaval/`) — BM25 implemented from scratch (Lucene IDF
   variant, k1=1.5, b=0.75; see `bm25_formulas.py` / `bm25_loop.py`). The
   indexed text is the section title + the file path + the chunk text, so a
   question that names a file or a function can match on the path and the
   title too. Tokenization is kind-aware — see "Tokenizer experiment" above.
   The built index (term weights, doc lengths) is persisted as JSON under
   `data/processed/bm25/` and parsed once per process (`functools.lru_cache`)
   rather than re-read on every query — an earlier version re-parsed the
   multi-MB weights file on every single `search()` call, which made
   `search_dataset` take ~50 seconds per 100 questions; caching brought that
   down to ~7.5 seconds.
4. **Answer** (`src/generator.py`) — the top chunks are added to the context in
   ranking order until a 3,000-token budget is full. The system prompt tells the
   model to use only the context, not to add dates, numbers or names that are not
   in it, to copy commands and code exactly, and to say "I don't know" otherwise.
   Thinking mode is turned off (`enable_thinking=False`) for faster, cleaner output.

### Why BM25 and not embeddings?

Questions about a codebase are full of exact identifiers (function names, flags,
file names). TF-IDF-style scoring rewards words that are rare in the corpus but
frequent in a chunk, which is exactly what those identifiers are. BM25 is the
improved form of TF-IDF used by search engines such as tantivy (the library
this project started with before the ranking was reimplemented from scratch).
It runs on CPU, needs no model download, and already reached the recall
targets above.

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
  retreaval/       BM25 from scratch: formulas, scoring loop, tokenizer,
                   build_index/search (used by the pipeline)
  bm25_tantivy.py  old tantivy-backed BM25 index and search (unused now)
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
https://www.elastic.co/jp/blog/practical-bm25-part-2-the-bm25-algorithm-and-its-variables
https://en.wikipedia.org/wiki/Tf%E2%80%93idf
短い版
For IDF, I used the Lucene variant of the formula. With the original BM25 formula, the IDF becomes negative for terms that appear in more than half of the chunks.

式も入れた版
IDF. I used the Lucene variant of the BM25 IDF:
IDF(t) = ln( (N − df(t) + 0.5) / (df(t) + 0.5) + 1 )
where N is the number of chunks and df(t) is the number of chunks containing term t. In the original BM25 formula (without the + 1), the IDF becomes negative for terms that appear in more than half of the chunks, so matching a very common word would lower a chunk's score. The + 1 keeps the IDF positive. This is also the formula used by Elasticsearch and by bm25s (method="lucene"), which let me check my implementation against bm25s.
