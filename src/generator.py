from functools import lru_cache
from typing import Any
import torch

from src.model import MinimalSource
from src.config import MODEL_NAME
from src.corpus import load_span
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase


# SYSTEM_PROMPT = (
#     "You answer questions about the vLLM codebase. "
#     "Use only the context below. "
#     "If the context does not contain the detailed answer, say that you don't know. "
#     "Answer in a few sentences."
# )

SYSTEM_PROMPT = (
    "You answer questions about the vLLM codebase "
    "using only the provided context. "
    "Do not add dates, numbers, names or other details "
    "that are not written in the context. "
    "If the context does not answer the question, say \"I don't know.\" "
    "Keep the answer short."
    "When the answer is a command or code, copy it exactly as written in the context, without shortening it."
)


@lru_cache
def _load_model() -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
    return tokenizer, model


def build_context(
        sources: list[MinimalSource],
        tokenizer: PreTrainedTokenizerBase,
        Max_context_tokens: int
) -> str:
    parts: list[str] = []
    token_counter = 0
    for source in sources:
        text = load_span(source.file_path,
                         source.first_character_index,
                         source.last_character_index)
        block = f"[{source.file_path}]\n{text}\n"
        num_tokens = len(tokenizer.encode(block))
        if token_counter + num_tokens > Max_context_tokens:
            break
        parts.append(block)
        token_counter += num_tokens
    return "\n".join(parts)


def build_messages(question: str,
                   source: list[MinimalSource],
                   Max_context_tokens: int) -> str:

    build_context(text)


def generate_answer(question: str, sources: list[MinimalSource],
                    max_context_tokens: int = 3000
    ) -> str:
    """_summary_

    Args:
        question (str): _description_
        sources (list[MinimalSource]): _description_
        max_context_tokens (int, optional): _description_. Defaults to 3000.

    Returns:
        str: _description_
    """

    tokenizer, model = _load_model()
    context = build_context(sources, tokenizer, max_context_tokens)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content":
         f"Context:\n{context}\n\nQuestion:\n{question}"}
        #  f"Context:\n{context}\n\nQuestion: {question}\n"
        #  "Answer using only the context above. "
        #  "If a detail is not in the context, do not guess it."}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generated_ids = model.generate(**model_inputs, max_new_tokens=260)
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
    return str(tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n"))
