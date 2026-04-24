"""Shared tokenisation / collation for teacher and student.

Input format (matches midterm report):
    x = [BOS] <prompt>:P  <response_a>:R_A  <response_b>:R_B  [EOS]

Prompt is truncated to `max_prompt_length` tokens, the rest of the budget is
split evenly between the two responses so that the beginning of every response
is preserved (where quality information typically lies).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import PreTrainedTokenizerBase


@dataclass
class TokenizeCfg:
    max_length: int = 3072
    max_prompt_length: int = 1024


def _encode_row(row, tokenizer: PreTrainedTokenizerBase, cfg: TokenizeCfg):
    prompt = "<prompt>: " + (row["prompt"] or "")
    resp_a = "\n\n<response_a>: " + (row["response_a"] or "")
    resp_b = "\n\n<response_b>: " + (row["response_b"] or "")
    p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    a = tokenizer(resp_a, add_special_tokens=False)["input_ids"]
    b = tokenizer(resp_b, add_special_tokens=False)["input_ids"]

    if len(p) > cfg.max_prompt_length:
        p = p[-cfg.max_prompt_length:]
    budget = max(0, cfg.max_length - len(p) - 2)
    each = budget // 2
    # Keep the *beginning* of each response (quality cues tend to be up front).
    a = a[:each]
    b = b[:each]

    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    input_ids = [bos] + p + a + b + [eos]
    return input_ids, [1] * len(input_ids), len(input_ids)


def encode_dataframe(
    df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    cfg: TokenizeCfg,
    with_label: bool = True,
    soft_labels: Optional[np.ndarray] = None,
) -> Dataset:
    """Turn a pandas DataFrame into a HF `datasets.Dataset`."""
    rows = []
    for i, row in df.iterrows():
        ids, mask, length = _encode_row(row, tokenizer, cfg)
        item = {"input_ids": ids, "attention_mask": mask, "length": length}
        if with_label:
            item["labels"] = int(row["label"])
        if soft_labels is not None:
            item["teacher_prob"] = soft_labels[i].tolist()
        rows.append(item)
    return Dataset.from_list(rows)


class PadCollator:
    """Right-pad a batch of variable-length sequences with the tokenizer pad id.

    Also forwards float `teacher_prob` fields (for KD) unchanged.
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase, pad_multiple: int = 8):
        self.pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        self.pad_multiple = pad_multiple

    def __call__(self, features):
        has_labels = "labels" in features[0]
        has_teacher = "teacher_prob" in features[0]

        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_multiple:
            max_len = ((max_len + self.pad_multiple - 1) // self.pad_multiple) * self.pad_multiple

        input_ids = torch.full((len(features), max_len), self.pad_id, dtype=torch.long)
        attn = torch.zeros((len(features), max_len), dtype=torch.long)
        for i, f in enumerate(features):
            n = len(f["input_ids"])
            input_ids[i, :n] = torch.tensor(f["input_ids"], dtype=torch.long)
            attn[i, :n] = torch.tensor(f["attention_mask"], dtype=torch.long)

        batch = {"input_ids": input_ids, "attention_mask": attn}
        if has_labels:
            batch["labels"] = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        if has_teacher:
            batch["teacher_prob"] = torch.tensor(
                [f["teacher_prob"] for f in features], dtype=torch.float32
            )
        return batch
