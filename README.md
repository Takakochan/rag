*This project has been created as part of the 42 curriculum by tkunugi.*

# RAG against the machine — Q&A over the vLLM codebase

## Description

A retrieval-augmented generation (RAG) system that answers questions about the
[vLLM](https://github.com/vllm-project/vllm) repository (v0.10.1), built as a
project at [Codam](https://www.codam.nl/) (42 Network).

It splits the vLLM code and docs into chunks, indexes them with BM25, finds the
chunks that match a question, and lets a small local model (Qwen3-0.6B) answer
**using only those chunks**. If the context does not contain the answer, the
model is told to say *"I don't know."*

### Status (December 2026)

| Part | Status |
|---|---|
| Chunking (Python and Markdown) | ✅ done |
| BM25 index and search (from scratch, `src/retrieval/`) | ✅ done, in production |
| Search over a question set → JSON | ✅ done (valid for the grader) |
| Answer generation over a question set → JSON | ✅ done |
| CLI with Python Fire | ✅ `index`, `search`, `search_dataset`, `answer`, `answer_dataset`, `evaluate` |
| `answer` (one question) and `evaluate` (recall@k) commands | ✅ done |
| Bonus 1: semantic embeddings | ✅ index and search done (`--semantic`), recall measured |
| Bonus 2: hybrid retrieval | ✅ RRF (`--mode=hybrid`), recall measured |
| Bonus 5: local HTTP API | ✅ `search`/`answer` over FastAPI (`serve`) |
| Bonus 3: incremental indexing | ✅ content-hash cache, reuses unchanged embeddings |
| Bonus 4: caching | ⬜ not yet |

## Instructions

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Put the vLLM 0.10.1
source in `data/raw/vllm-0.10.1/`.

```bash
uv sync          # or: make install
make lint        # flake8 + mypy
make test        # pytest
```

The generation model (~1.2 GB) and the embedding model are downloaded on the
first run. On machines with a small home directory, put the caches on a larger
disk first:

```bash
export HF_HOME=/sgoinfre/<login>/hf
export UV_CACHE_DIR=/sgoinfre/<login>/uv-cache
```

## Example usage

```bash
# 1. Build the index (BM25 only, a few seconds)
uv run python -m src index --max_chunk_size 2000

#    ... or BM25 + sentence embeddings for semantic search (~2.5 min)
uv run python -m src index --max_chunk_size 2000 --semantic

# 2. Search one question
uv run python -m src search "How do I load a LoRA adapter?" --k 5

#    ... with semantic or hybrid search instead of BM25 (needs `index --semantic`)
uv run python -m src search "How do I load a LoRA adapter?" --k 5 --mode=semantic
uv run python -m src search "How do I load a LoRA adapter?" --k 5 --mode=hybrid

# 3. Search a whole question set
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 10 \
    --save_directory data/output/search_results/UnansweredQuestions

# 4. Score the search results with the official grader
./moulinette/moulinette-ubuntu evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/datasets/AnsweredQuestions/dataset_docs_public.json \
    --k 10 --max_context_length 2000

# 5. Generate answers for the search results
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

`search` and `search_dataset` take `--mode=bm25` (the default),
`--mode=semantic` or `--mode=hybrid`. To report recall@k without the grader,
use the project's own `evaluate` command:

```bash
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

<!-- TODO: add an `answer` example -->

## System architecture

```
vLLM repo ──► chunking ──► BM25 index (from scratch, src/retrieval/)
                     └──► sentence embeddings (bonus, src/semantic.py)
                                 │
question ──────────────────► top-k chunks ──► Qwen3-0.6B ──► answer + sources
```

1. **Corpus** — `vllm/**/*.py`, `docs/**/*.md` and top-level `*.md` / `*.txt` files.
2. **Chunking** — see [Chunking strategy](#chunking-strategy).
3. **Index** — BM25 weights and document lengths are persisted as JSON under
   `data/processed/bm25/`; embeddings under `data/processed/semantic/`.
4. **Retrieval** — see [Retrieval method](#retrieval-method).
5. **Answer** (`src/generator.py`) — the top chunks are added to the context in
   ranking order until a 3,000-token budget is full. The system prompt tells the
   model to use only the context, not to add dates, numbers or names that are not
   in it, to copy commands and code exactly, and to say "I don't know" otherwise.
   Thinking mode is turned off (`enable_thinking=False`) for faster, cleaner output.

### Project layout

```
src/
  __main__.py      CLI (Python Fire)
  config.py        paths and default settings
  corpus.py        collect and read files, load a character span
  chunker.py       choose the chunker by file type
  chunkers/own.py  Python (ast) and Markdown (heading) chunkers
  chunkers/library.py  alternative chunker using semantic-text-splitter
  retrieval/       BM25 from scratch: formulas, scoring loop, tokenizer,
                   build_index/search (used by the pipeline)
  semantic.py      embedding model, embedding index, cosine scoring (bonus)
  hybrid.py        Reciprocal Rank Fusion of BM25 and semantic results (bonus)
  bm25_tantivy.py  old tantivy-backed BM25 index and search (unused now)
  pipeline.py      index / search_dataset / answer_dataset
  generator.py     context building and answer generation with Qwen3-0.6B
  model.py         pydantic data models for the input and output files
tests/             pytest
dev/               small experiments with the model
```

Design board (Figma): https://www.figma.com/board/VkzmhGaAI1gtpODCYOvYir/RAG?node-id=0-1&p=f&t=ZLIzT67IOOQezdpc-0

## Chunking strategy

Implemented in `src/chunkers/own.py`. Each chunk keeps its file path and exact
character offsets, because the evaluation compares offsets: the chunk text is
always `text[first_character_index:last_character_index]` of the original file.

- **Python**: split with `ast` at top-level functions and classes, so a chunk is
  usually one complete function or class. Files that do not parse fall back to
  line-based splitting.
- **Markdown**: split at headings (headings inside YAML front matter are
  ignored). A very small section (< 200 characters) is merged into the next
  one if the result still fits.
- Every chunk is at most 2,000 characters (the grader rejects any source longer
  than its `max_context_length` of 2,000).

An alternative chunker based on `semantic-text-splitter` is kept in
`src/chunkers/library.py` for comparison. <!-- TODO: report its recall, or remove this line -->

## Retrieval method

### BM25, from scratch

BM25 is implemented in `src/retrieval/` (`bm25_formulas.py`, `bm25_loop.py`)
with `k1 = 1.5` and `b = 0.75`. The indexed text is the section title + the file
path + the chunk text, so a question that names a file or a function can match
on the path and the title too.

For IDF I used the Lucene variant of the BM25 IDF:

```
IDF(t) = ln( (N − df(t) + 0.5) / (df(t) + 0.5) + 1 )
```

where `N` is the number of chunks and `df(t)` the number of chunks containing
term `t`. In the original BM25 formula (without the `+ 1`), the IDF becomes
negative for terms that appear in more than half of the chunks, so matching a
very common word would lower a chunk's score. The `+ 1` keeps the IDF positive.
This is also the formula used by Elasticsearch and by `bm25s` (`method="lucene"`),
which let me check my implementation against `bm25s`.

The ranking itself (IDF, term weights, scoring loop) was written from scratch
rather than using the `tantivy` library, as a way to understand the algorithm
rather than just call it. The old `tantivy`-backed implementation
(`src/bm25_tantivy.py`) is still in the repo but is no longer used by the pipeline.

### Kind-aware tokenizer ("Hybrid A")

A chunk is tokenized with a split tokenizer if it is a code chunk
(`ChunkKind.CODE`) and with the plain tokenizer if it is a docs chunk. The split
tokenizer breaks snake_case (`.split("_")`) and camelCase (regex lookaround
`(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])`), so code identifiers are
searchable by their parts. Since which kind a *question* is about isn't known
ahead of retrieval, the query is tokenized both ways and the token lists are
unioned (with `dict.fromkeys` to dedupe), then searched against one shared BM25
index (`src/retrieval/tokenize.py`). See
[Design decisions](#design-decisions) for the alternatives I tried.

### Semantic embeddings (bonus)

Each chunk is embedded with `all-MiniLM-L6-v2` (384 dimensions, L2-normalized),
so cosine similarity is a single dot product `embeddings @ query`. The vectors
are stored as `embeddings.npy`, in the same row order as the chunk list, next to
an `embeddings_meta.json` file (model name, dimensions, chunk count,
normalization, `max_seq_length`).

Semantic-only search is selected with `--mode=semantic` on `search` and
`search_dataset`. Recall on the public question sets (`--k 10`), measured with
the project's `evaluate` command, which gives exactly the grader's numbers for
the BM25 results:

| Question set | Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---|---|---|---|---|
| Documentation | BM25 | 60.0% | 72.0% | **82.0%** | 86.0% |
| Documentation | Semantic, `max_seq_length` 128 | 44.0% | 61.0% | 69.0% | 72.0% |
| Documentation | Semantic, `max_seq_length` 256 | 41.0% | 57.0% | 66.0% | 71.0% |
| Code | BM25 | 48.5% | 73.7% | **84.8%** | 89.9% |
| Code | Semantic, `max_seq_length` 128 | 25.3% | 40.4% | 43.4% | 51.5% |
| Code | Semantic, `max_seq_length` 256 | 25.3% | 36.4% | 41.4% | 54.5% |

Semantic search alone stays well below BM25 and below both targets (80% docs,
50% code), and the gap is much larger on code questions.

- **Truncation is not the main problem.** Chunks are up to 2,000 characters,
  often more than 128 tokens, so I expected 256 tokens to help. It did not:
  recall@5 was slightly *higher* at 128 (docs 69.0% vs. 66.0%, code 43.4% vs.
  41.4%). The differences are only a few questions out of 100, but the longer
  input clearly does not pay for its extra indexing time.
- **A general-purpose model** (hypothesis, not yet tested). `all-MiniLM-L6-v2`
  was trained on English sentences, not code. Code questions name exact
  identifiers, which BM25 with the split tokenizer matches part by part.

It does find different things, though. For *"How does PagedAttention manage KV
cache?"*, BM25's top 5 were attention kernel backends (files full of the words
"paged" and "attention"), while semantic search returned the design document
`docs/design/paged_attention.md` and the KV cache manager code
(`vllm/v1/core/kv_cache_utils.py`, `kv_cache_coordinator.py`).

### Hybrid retrieval (bonus)

`--mode=hybrid` combines BM25 and semantic search with Reciprocal Rank Fusion
(Cormack et al., 2009), in `src/hybrid.py`. Each retriever returns its top k
chunks (k = 10 in the measurements below), every chunk gets

```
RRF(d) = Σ 1 / (60 + rank_i(d))
```

summed over the lists it appears in (ranks start at 1), and the k chunks with
the highest score are returned. RRF uses only the ranks, so BM25 scores and
cosine similarities never have to be put on the same scale, which is the
problem that broke score-based routing in
[Tokenizer: what I tried](#tokenizer-what-i-tried-in-order).

| Question set | Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---|---|---|---|---|
| Documentation | BM25 | 60.0% | 72.0% | **82.0%** | 86.0% |
| Documentation | Hybrid, `max_seq_length` 128 | 60.0% | 74.0% | **82.0%** | 89.0% |
| Documentation | Hybrid, `max_seq_length` 256 | 62.0% | 74.0% | 79.0% | 89.0% |
| Documentation | Hybrid, 128, 50 candidates per retriever | 60.0% | 72.0% | 78.0% | 85.0% |
| Code | BM25 | 48.5% | 73.7% | **84.8%** | 89.9% |
| Code | Hybrid, `max_seq_length` 128 | 45.5% | 68.7% | 75.8% | 87.9% |
| Code | Hybrid, `max_seq_length` 256 | 42.4% | 70.7% | 76.8% | 87.9% |
| Code | Hybrid, 128, 50 candidates per retriever | 41.4% | 59.6% | 66.7% | 79.8% |

- **Docs: a small gain.** With `max_seq_length` 128, recall@5 stays at 82.0%
  and recall@3 and recall@10 go up (72.0% → 74.0%, 86.0% → 89.0%): semantic
  search brings in some correct chunks that BM25 ranks lower.
- **Code: a clear loss.** Recall drops at every k, and recall@5 falls from
  84.8% to 75.8%. Semantic search alone gets only 43.4% on code questions, and
  RRF gives both lists the same weight, so its wrong top results push correct
  BM25 results out of the top 5.
- **128 vs. 256 tokens:** no consistent difference (one to three questions
  either way), and docs recall@5 falls below the 80% target at 256. So 128
  stays, as for semantic search alone.
- **More candidates made it worse.** I expected that taking the top 50 from
  each retriever instead of the top 10 would help, because a chunk ranked 11th
  by BM25 and 3rd by semantic search would then get both scores. Instead,
  recall dropped on both sets (docs recall@5 82.0% → 78.0%, code 75.8% →
  66.7%). With `c = 60` the rank differences are small: a chunk ranked 40th in
  both lists scores 1/100 + 1/100 = 0.020, more than a chunk ranked 1st in only
  one list (1/61 ≈ 0.016). Deeper lists produce many such mediocre overlaps,
  and on code questions most of the semantic candidates are wrong. So each
  retriever contributes only its top k.

BM25 alone therefore stays the default, and hybrid search is opt-in.

### Local HTTP API (bonus)

`src/api.py` exposes the same `search` and `answer` operations as the CLI
over HTTP, with [FastAPI](https://fastapi.tiangolo.com/):

```bash
uv run python -m src serve           # http://127.0.0.1:8000, override with --host/--port
```

| Endpoint | Method | Query params | Returns |
|---|---|---|---|
| `/` | GET | — | redirects to `/docs` |
| `/search` | GET | `query`, `k` (default 10), `mode` (`bm25`/`semantic`/`hybrid`) | list of sources |
| `/answer` | POST | `query`, `k` (default 10) | answer + sources |

`/docs` serves an interactive Swagger UI to try both endpoints from the
browser. An invalid `mode` or a missing semantic index returns a `400`/`404`
with a JSON `detail` message instead of a raw `500`.

```bash
curl "http://127.0.0.1:8000/search?query=How+do+I+load+a+LoRA+adapter?&k=5"
curl -X POST "http://127.0.0.1:8000/answer?query=How+do+I+load+a+LoRA+adapter?"
```

### Incremental indexing (bonus)

`index --semantic` keeps a content-hash manifest
(`data/processed/semantic/manifest.json`) mapping each file path to a SHA-256
hash of its contents. On each run:

- files whose hash is unchanged **reuse** their stored embedding rows instead
  of being re-embedded
- only new or changed files go through the (slow) embedding model

This targets the embedding step specifically, since it is by far the
dominant cost of `--semantic` (the BM25/lexical index is rebuilt fully every
time, as it only takes a couple of seconds for the whole corpus). Measured on
the full vLLM corpus (976 files, 12,443 chunks):

| Run | Time | Notes |
|---|---|---|
| First run | ~181s | every file embedded |
| No changes | ~8s | 0 files re-embedded, all reused |
| 1 file changed | ~9s | only that file re-embedded |

## Performance analysis

All BM25 recall numbers are from the project's official grader (`moulinette`)
on the public question sets; the semantic-search numbers are from the
project's own `evaluate` command, which reproduces the grader's BM25 numbers
exactly. Measured on a campus machine (4 CPU cores, no GPU).

### Recall

| Question set | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Target @5 |
|---|---|---|---|---|---|---|
| Documentation | 100 | 60.0% | 72.0% | **82.0%** | 86.0% | 80% |
| Code | 99 | 48.5% | 73.7% | **84.8%** | 89.9% | 50% |

### Effect of chunk size

BM25 only, public datasets, `search_dataset --k 10`.

| `--max_chunk_size` | Chunks | Docs @1 | Docs @3 | Docs @5 | Docs @10 | Code @1 | Code @3 | Code @5 | Code @10 |
|---|---|---|---|---|---|---|---|---|---|
| **2000 (default)** | 12,443 | 60.0% | 72.0% | **82.0%** | 86.0% | 48.5% | 73.7% | **84.8%** | 89.9% |
| 1000 | 19,085 | 61.0% | 75.0% | 80.0% | 86.0% | 48.5% | 71.7% | 80.8% | 88.9% |
| 500 | 33,694 | 61.0% | 72.0% | 76.0% | 82.0% | 51.5% | 70.7% | 78.8% | 86.9% |

Smaller chunks slightly improve recall@1 (more focused chunks win the top
spot), but recall@5 and @10 drop steadily: docs recall@5 goes from 82.0% (2000)
to 80.0% (1000) and 76.0% (500), below the 80% target. My hypothesis: when one
function or section is split into many small chunks, its pieces fill several
of the top-k slots, leaving less room for the other relevant locations. Since
the grader counts a hit at an IoU of only 0.05, one larger chunk that covers
the right region is enough, so 2000 characters stays the default.

### Tantivy vs. from-scratch BM25: how much does tokenization matter?

Both backends in this repo (`src/bm25_tantivy.py`, kept but unused, and
`src/retrieval/`) index the exact same text per chunk (`title + file_path +
body`) and use the same Lucene-style BM25 IDF. The main difference between
them is tokenization. They are not identical otherwise: tantivy uses its
default `k1=1.2` (mine uses `k1=1.5`, both use `b=0.75`), and tantivy stores
document lengths approximately.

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

### Speed

| Step | Time | Limit |
|---|---|---|
| `index`, BM25 only, `--max_chunk_size 2000` (12,443 chunks) | ~7 s | 5 min |
| `index`, BM25 only, `--max_chunk_size 500` (33,694 chunks) | ~9 s | 5 min |
| `index --semantic`, `max_seq_length` 256, 2000 | 4 min 35 s | – |
| `index --semantic`, `max_seq_length` 128, 2000 | **2 min 35 s** | – |
| `index --semantic`, `max_seq_length` 128, 1000 (19,085 chunks) | 5 min 29 s | – |
| `search_dataset`, ~200 public questions | ~15 s | 90 s |
| `search_dataset --mode=hybrid`, 99 code questions (model cached) | ~23 s | 90 s for 200 |

Embedding speed benchmark (1,037 sampled chunks, extrapolated to the full corpus):

| Embedding setting | Full-corpus estimate | Mean cosine similarity to baseline |
|---|---|---|
| `max_seq_length` 256, batch 32 (baseline) | ~248 s | 1.00 |
| `max_seq_length` 256, batch 128 | ~286 s | – |
| `max_seq_length` 128, batch 32 | **~140 s** | 0.92 |

Loading Qwen3-0.6B with `dtype=torch.float32` made generation about **3 times
faster** on CPU:

```python
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
```

## Design decisions

### Why BM25 as the main retriever

Questions about a codebase are full of exact identifiers (function names, flags,
file names). TF-IDF-style scoring rewards words that are rare in the corpus but
frequent in a chunk, which is exactly what those identifiers are. BM25 is the
improved form of TF-IDF used by search engines such as tantivy (the library
this project started with before the ranking was reimplemented from scratch).
It runs on CPU, needs no model download, and already reached the recall
targets on its own. Semantic embeddings are added as a bonus to catch
paraphrased questions that share few words with the source. On the public
question sets, semantic search alone stayed well below BM25 (docs recall@5
69.0% vs. 82.0%, code 43.4% vs. 84.8%; see
[Semantic embeddings](#semantic-embeddings-bonus)), so BM25 stays the main
retriever. Fusing the two with RRF helped documentation questions slightly but
cost 9 points of code recall@5 (see [Hybrid retrieval](#hybrid-retrieval-bonus)),
so BM25 alone stays the default.

### Tokenizer: what I tried, in order

Early on, the from-scratch BM25 tokenized everything the same way: lowercase,
whole words. That is fine for prose, but it misses most of a codebase's
vocabulary — a question like *"How does `FusedMoEActivationFormat` work?"*
can only match a chunk containing that exact literal identifier, never a
chunk that happens to describe "fused", "activation", or "format" in
isolation. A query for `fused_batched_moe` has the same problem.

1. **Split tokenizer everywhere.** Split snake_case and camelCase for *all*
   text, docs included. Code recall went up, but docs recall dropped —
   splitting ordinary English words that happen to contain capitals, or chunk
   titles, adds noise that doesn't help natural-language questions.
2. **"Hybrid A": tokenize by chunk kind, union at query time.** This is what
   shipped (see [Retrieval method](#retrieval-method)).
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
   code. Score-based routing made docs recall collapse to 47.0%, because
   score scales aren't comparable across differently-sized/differently-
   tokenized corpora. A lexical/surface classifier (camelCase or underscore
   presence in the question) was still unreliable, partly because "vLLM"
   itself matches the camelCase pattern and appears in almost every question.
   Also, whenever such a classifier misroutes a code question to the
   docs-only pool (or vice versa), that question loses access to the other
   pool's chunks entirely — a classification mistake becomes a retrieval
   miss, not just a ranking change. None of these beat Hybrid A, so pool
   separation was abandoned.

**Why Hybrid A is enough:** unioning both tokenizations at query time means
a question never has to be classified at all — every query token that
*could* match either representation gets a chance to, and the kind-aware
chunk tokenization still keeps code identifiers searchable by their parts.
The corpus-imbalance problem that broke pool separation never comes up,
because docs and code chunks are never compared as separate populations.

### Embeddings

- **`max_seq_length` 128.** `all-MiniLM-L6-v2` was trained on 128-token inputs.
  Halving the input length halves embedding time and keeps `index` well under
  the 5-minute limit (4 min 35 s → 2 min 35 s). The cost is that tokens after
  the 128th are ignored, so a long chunk is represented by its beginning only;
  BM25 still sees the whole chunk. Measured against 256, recall did not suffer:
  it was the same or slightly better at 128 (see
  [Semantic embeddings](#semantic-embeddings-bonus)).
- **Embeddings are opt-in (`index --semantic`).** Embedding time grows with
  the number of chunks: at `--max_chunk_size 1000` (19,085 chunks) indexing
  with embeddings took 5 min 29 s, over the 5-minute limit, and 500 would be
  slower still. Plain `index` therefore builds BM25 only (a few seconds at any
  chunk size), and `--semantic` also builds the embedding index from the same
  chunk list in the same run, so the two can never disagree. Running `index`
  without `--semantic` deletes any old embedding files, so stale embeddings
  from a previous chunking are never used.
- **NumPy instead of a vector database.** 12,443 × 384 float32 is about 19 MB,
  so a brute-force dot product is fast enough; FAISS or Chroma would only add
  dependencies.
- **Metadata next to the vectors.** On load, the dimensions, the chunk count
  (against the chunk list) and L2 normalization are checked, and queries are
  embedded with the same model and settings as the index. A save first deletes
  the old metadata file and writes the new one last, so an interrupted save
  leaves no metadata and fails to load, instead of mixing old and new files.
- **No ONNX backend.** `sentence-transformers[onnx]` needs `transformers < 4.58`,
  while the generation stack uses `transformers >= 5`. The torch backend with a
  shorter `max_seq_length` was fast enough.

### Robust CLI

Every command validates its inputs and exits with an error message instead of
a traceback: empty or nonsensical query, `k` that is negative, non-integer or
boolean, missing file, a directory instead of a file, empty or malformed JSON,
JSON with the wrong schema, `max_chunk_size` outside 1–2000, unknown command.

## Challenges faced

### Hallucination or not?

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

### Search was too slow

An earlier version re-parsed the multi-MB BM25 weights file on every single
`search()` call, which made `search_dataset` take ~50 seconds per 100
questions. The index is now parsed once per process (`functools.lru_cache`),
which brought that down to ~7.5 seconds.

### Embeddings almost broke the indexing time limit

Adding the embedding index pushed `index` to 4 min 35 s, very close to the
5-minute limit. A small benchmark showed that a larger batch was *slower*, and
that `max_seq_length` 128 halves the time (see [Speed](#speed)). The ONNX
backend could not be used because of a dependency conflict (see
[Design decisions](#embeddings)). Measuring smaller chunk sizes then showed
that 1000 characters pushed indexing back over the limit (5 min 29 s), so the
embedding index was made opt-in with `index --semantic`.

### Code vs. docs questions

Making code identifiers searchable without hurting documentation questions took
four attempts (see [Tokenizer: what I tried](#tokenizer-what-i-tried-in-order)).

## Next steps

- Weighted RRF (a smaller weight for the semantic list), to see whether the
  drop on code questions can be reduced without tuning to the public question
  sets.
- Compare the library chunker (`semantic-text-splitter`) and English stemming
  against the current setup, and report how recall changes.
- Rerun the from-scratch BM25 with `k1=1.2` to compare with tantivy on equal terms.

## Resources

### References

- S. Robertson, H. Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, 2009
- Elastic, *Practical BM25 – Part 2: The BM25 Algorithm and its Variables*:
  https://www.elastic.co/blog/practical-bm25-part-2-the-bm25-algorithm-and-its-variables
- tf–idf (Wikipedia): https://en.wikipedia.org/wiki/Tf%E2%80%93idf
- P. Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, 2020
- N. Reimers, I. Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*, 2019

### Libraries and models

- tantivy-py: https://tantivy-py.readthedocs.io/en/latest/
- bm25s (used to check the from-scratch BM25)
- sentence-transformers and `all-MiniLM-L6-v2`: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B

### Use of AI

<!-- TODO: check every line against what you actually did, and name the parts -->
- **AI** was used as a tutor and reviewer: explaining concepts
  (BM25 and its IDF variants, tokenization, embeddings and normalization,
  `max_seq_length`), reviewing code I wrote, and helping read error messages.
- AI also wrote throw-away helper scripts that are not part of the submission:
  an edge-case test runner for the CLI and an embedding speed benchmark.
- <!-- TODO: check this matches what you did --> `rrf_fusion` in
  `src/hybrid.py` and the `mode` handling in `retrieve_sources` were written by
  Claude. I checked the RRF formula line by line and tested it with a
  hand-computed example (`tests/test_hybrid.py`).
- <!-- TODO: if a coding agent wrote parts of the code (e.g. the first version of the chunkers), say which parts and how you checked them -->
- All design choices, experiments and measurements in this README were run and
  checked by me with the official grader or the project's `evaluate` command.

