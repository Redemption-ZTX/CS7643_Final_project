"""Run a *frozen* (no-adapter) Gemma-2 backbone over the val split for the
'Frozen Gemma-2-9B' row in Table 5.1.

The model has a randomly initialized `score` head, so probabilities are
near-chance by construction; reporting them makes clear that QLoRA fine-tuning
is doing the heavy lifting, not just prompting the backbone.

Usage:
    python training/eval_frozen.py \
        --checkpoint unsloth/gemma-2-9b-it-bnb-4bit \
        --data_parquet ./artifacts/data/val_split.parquet \
        --out_dir ./artifacts/no_adapter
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
from transformers import (
    BitsAndBytesConfig,
    Gemma2ForSequenceClassification,
    GemmaTokenizerFast,
)
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))
from training._dataset import PadCollator, TokenizeCfg, encode_dataframe  # noqa: E402
from utils.metrics import summary  # noqa: E402


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="unsloth/gemma-2-9b-it-bnb-4bit")
    parser.add_argument("--data_parquet", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_prompt_length", type=int, default=384)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--subset", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.data_parquet)
    if args.subset is not None:
        df = df.head(args.subset).copy()
    df = df.reset_index(drop=True)

    tokenizer = GemmaTokenizerFast.from_pretrained(args.checkpoint)
    tokenizer.add_eos_token = True
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = Gemma2ForSequenceClassification.from_pretrained(
        args.checkpoint,
        num_labels=2,
        quantization_config=bnb,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()

    cfg = TokenizeCfg(max_length=args.max_length, max_prompt_length=args.max_prompt_length)
    ds = encode_dataframe(df, tokenizer, cfg, with_label="label" in df.columns)
    collator = PadCollator(tokenizer)

    probs = []
    bs = args.batch_size
    for i in tqdm(range(0, len(ds), bs), desc="frozen 9B inference"):
        batch_items = [ds[j] for j in range(i, min(i + bs, len(ds)))]
        batch = collator(batch_items)
        batch = {
            k: v.to(model.device)
            for k, v in batch.items()
            if k in ("input_ids", "attention_mask")
        }
        with torch.amp.autocast("cuda", enabled=True):
            out = model(**batch)
        p = F.softmax(out.logits[:, :2].float(), dim=-1).cpu().numpy()
        probs.append(p)
    probs = np.concatenate(probs, axis=0)

    np.save(args.out_dir / "prob_val.npy", probs.astype(np.float32))
    print(f"[frozen] saved probs shape={probs.shape}")

    if "label" in df.columns:
        y = df["label"].to_numpy()
        m = summary(y, probs)
        with open(args.out_dir / "metrics.json", "w") as f:
            json.dump(m, f, indent=2)
        print(f"[frozen] metrics: {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
