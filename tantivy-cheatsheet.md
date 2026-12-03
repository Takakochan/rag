# tantivy チートシート（bm25_tantivy.py 用）

インデックス作成と BM25 検索で必要な `tantivy`（Python 版、v0.27）の使い方だけをまとめたもの。

## 0. 全体の流れ

```
スキーマ（欄の定義） → インデックス作成 → writer で文書を追加 → commit
                                                        ↓
                         質問 → parse_query → searcher.search → 上位 k 件
```

## 1. スキーマ：インデックスの欄を決める

```python
import tantivy

builder = tantivy.SchemaBuilder()
builder.add_text_field("file_path", stored=True, tokenizer_name="raw")
builder.add_integer_field("start", stored=True)
builder.add_integer_field("end", stored=True)
builder.add_text_field("title", stored=True)
builder.add_text_field("body", stored=False)
schema = builder.build()
```

| 引数 | 意味 |
|---|---|
| `stored=True` | 検索結果として値を取り出せる。返したい値（パス・範囲）に付ける |
| `stored=False` | 検索には使えるが、値は取り出せない。本文はこれでよい（`load_span` で読める） |
| `tokenizer_name="raw"` | 単語に分けず、文字列をそのまま1語として扱う。パスなど |
| `tokenizer_name="en_stem"` | 英語の語尾をそろえる（`loading` → `load`）。言い換えに強くなる |

- 何も指定しないと `default`：英数字以外で区切って小文字にする。`max_model_len` は `max` / `model` / `len` になる。
- スキーマを変えたら、インデックスは作り直す。

## 2. インデックスを作る・開く

```python
index = tantivy.Index(schema, path="data/processed/tantivy", reuse=False)  # 新しく作る
index = tantivy.Index.open("data/processed/tantivy")                       # 既存を開く
tantivy.Index.exists("data/processed/tantivy")                             # あるか確認
```

- `path` のフォルダは先に作っておく（`Path(...).mkdir(parents=True, exist_ok=True)`）。
- `reuse=False` は、前のインデックスを捨てて作り直す。`index` コマンドでは毎回これでよい。
- `path` を省くとメモリ上だけのインデックスになる（テスト用に便利）。

## 3. 文書を追加する：writer

```python
writer = index.writer()                 # heap_size=... でメモリ量を指定できる
writer.add_document(tantivy.Document(
    file_path=chunk.file_path,
    start=chunk.first_char_index,
    end=chunk.last_char_index,
    title=chunk.title,
    body=text[chunk.first_char_index:chunk.last_char_index],
))
writer.commit()                         # ここで初めてディスクに確定する
writer.wait_merging_threads()           # 任意：裏の整理処理が終わるまで待つ
```

- **`commit()` を忘れると、何も保存されない。** 1チャンクごとではなく、全部入れてから1回呼ぶ（速い）。
- 1チャンク = 1文書。

## 4. 検索する

```python
index.reload()                          # commit 直後に同じ index で検索するときは必要
searcher = index.searcher()
query = index.parse_query("load lora adapter", ["title", "body"])
hits = searcher.search(query, 10).hits  # [(score, DocAddress), ...] スコアの高い順

for score, address in hits:
    doc = searcher.doc(address)
    doc["file_path"][0], doc["start"][0], doc["end"][0]   # 値は必ずリストで返る
```

- 点数はデフォルトで **BM25**。自分で計算する必要はない。
- `doc["欄名"]` はリスト。1つしか入れていなくても `[0]` を付ける。`doc.to_dict()` で全部見られる。
- `stored=False` の欄は `doc` から取り出せない。

### 欄ごとの重み

```python
query = index.parse_query(q, ["title", "body"], field_boosts={"title": 2.0})
```

見出しや関数名に一致したら点数を2倍にする、など。

## 5. 質問の文字列の扱い（落ちないために）

`parse_query` は検索式の文法（`AND` / `OR` / `"..."` / `field:値` / `( )` など）を解釈するので、記号の入った質問で `ValueError` になる。

```python
index.parse_query("foo(:", ["body"])    # → ValueError: Syntax Error
```

対策はどちらか：

```python
import re
words = re.findall(r"\w+", question)    # 単語だけ取り出す
if not words:
    return []                           # 空の質問・記号だけの質問
query = index.parse_query(" ".join(words), ["body"])
```

```python
query, errors = index.parse_query_lenient(question, ["body"])   # エラーを無視して解釈
```

- 単語が複数あると、デフォルトでは **OR**（どれかを含めばヒット、たくさん含むほど高得点）。
- `k <= 0` も先に弾いておく。

## 6. 試し方

```bash
uv run python -c "
import tantivy
idx = tantivy.Index.open('data/processed/tantivy')
s = idx.searcher()
print('docs:', s.num_docs)
q = idx.parse_query('lora adapter endpoint', ['body'])
for score, a in s.search(q, 5).hits:
    d = s.doc(a)
    print(round(score, 2), d['file_path'][0], d['start'][0], d['end'][0])
"
```

## チェックリスト

- [ ] `file_path` / `start` / `end` が `stored=True`
- [ ] `file_path` はコーパスのパスと完全に同じ文字列（`data/raw/vllm-0.10.1/...`）
- [ ] 全部入れた後に `commit()` している
- [ ] 記号だけ・空の質問、`k=0` で落ちない
- [ ] `num_docs` がチャンク数と一致する
- [ ] インデックス作成が5分以内
