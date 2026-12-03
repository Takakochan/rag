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
