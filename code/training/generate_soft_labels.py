"""Run the fine-tuned teacher over any data split and cache soft-label probabilities.

These soft labels are consumed by `train_student.py` for KD.

Usage:
    python training/generate_soft_labels.py \
        --teacher_dir ./artifacts/teacher/final \
        --base_checkpoint unsloth/gemma-2-9b-it-bnb-4bit \
        --data_parquet ./artifacts/data/train_split.parquet \
        --out ./artifacts/teacher/soft_labels_train.npy

    python training/generate_soft_labels.py \
        --teacher_dir ./artifacts/teacher/final \
        --data_parquet ./artifacts/data/val_split.parquet \
        --out ./artifacts/teacher/prob_val.npy
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import (
    BitsAndBytesConfig,
    Gemma2ForSequenceClassification,
    GemmaTokenizerFast,
)
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))
from training._dataset import PadCollator, TokenizeCfg, encode_dataframe  # noqa: E402
from utils.metrics import summary  # noqa: E402


def load_teacher(base_checkpoint: str, adapter_dir: str):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = Gemma2ForSequenceClassification.from_pretrained(
        base_checkpoint,
        num_labels=2,
        quantization_config=bnb,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model


@torch.no_grad()
def run_inference(model, tokenizer, df: pd.DataFrame, cfg: TokenizeCfg, batch_size: int):
    ds = encode_dataframe(df, tokenizer, cfg, with_label="label" in df.columns)
    collator = PadCollator(tokenizer)

    probs = []
    for i in tqdm(range(0, len(ds), batch_size), desc="teacher inference"):
        batch_items = [ds[j] for j in range(i, min(i + batch_size, len(ds)))]
        batch = collator(batch_items)
        batch = {k: v.to(model.device) for k, v in batch.items() if k in ("input_ids", "attention_mask")}
        with torch.amp.autocast("cuda", enabled=True):
            out = model(**batch)
        p = F.softmax(out.logits[:, :2].float(), dim=-1).cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_dir", required=True, type=Path)
    parser.add_argument("--base_checkpoint", default="unsloth/gemma-2-9b-it-bnb-4bit")
    parser.add_argument("--data_parquet", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max_length", type=int, default=3072)
    parser.add_argument("--max_prompt_length", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--subset", type=int, default=None)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.data_parquet)
    if args.subset is not None:
        df = df.head(args.subset).copy()
    df = df.reset_index(drop=True)

    tokenizer = GemmaTokenizerFast.from_pretrained(args.base_checkpoint)
    tokenizer.add_eos_token = True
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_teacher(args.base_checkpoint, str(args.teacher_dir))
    model.config.pad_token_id = tokenizer.pad_token_id

    cfg = TokenizeCfg(max_length=args.max_length, max_prompt_length=args.max_prompt_length)
    probs = run_inference(model, tokenizer, df, cfg, batch_size=args.batch_size)

    np.save(args.out, probs.astype(np.float32))
    print(f"[teacher-infer] saved probs shape={probs.shape} -> {args.out}")

    if "label" in df.columns:
        y = df["label"].to_numpy()
        m = summary(y, probs)
        print(f"[teacher-infer] metrics: {m}")
        with open(args.out.with_suffix(".metrics.json"), "w") as f:
            json.dump(m, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
