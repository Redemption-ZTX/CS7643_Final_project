"""H2: Gemma-2-9B-it teacher with 4-bit QLoRA for pairwise preference classification.

The forward pass goes:

    x = concat(prompt, response_a, response_b)
    h = Gemma2Model(x)               # last hidden state
    logits = score(h_last_token)     # linear head -> 2 logits
    y_hat = softmax(logits)

LoRA is applied to q/k/v projections of the upper (42 - freeze_layers) layers.
Only the score head and LoRA weights are updated.

Usage (full run):
    python training/train_teacher.py \
        --data_dir ./artifacts/data --out_dir ./artifacts/teacher

Smoke test (≈5 min, fits on 1×T4):
    python training/train_teacher.py \
        --data_dir ./artifacts/data --out_dir ./artifacts/teacher_smoke \
        --subset 200 --max_length 768 --max_prompt_length 256
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, log_loss
from transformers import (
    BitsAndBytesConfig,
    EvalPrediction,
    Gemma2ForSequenceClassification,
    GemmaTokenizerFast,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.config import TEACHER  # noqa: E402
from training._dataset import PadCollator, TokenizeCfg, encode_dataframe  # noqa: E402


def build_model(checkpoint: str, cfg):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = Gemma2ForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels=2,
        quantization_config=bnb,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=cfg.target_modules,
        layers_to_transform=[i for i in range(cfg.total_layers) if i >= cfg.freeze_layers],
        lora_dropout=cfg.lora_dropout,
        bias=cfg.lora_bias,
        task_type=TaskType.SEQ_CLS,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model


def compute_metrics(eval_preds: EvalPrediction) -> dict:
    preds = eval_preds.predictions
    labels = eval_preds.label_ids
    probs = torch.from_numpy(preds).float().softmax(-1).numpy()
    return {
        "log_loss": log_loss(labels, probs[:, 1], labels=[0, 1]),
        "acc": accuracy_score(labels, probs.argmax(-1)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--checkpoint", default=TEACHER.checkpoint)
    parser.add_argument("--max_length", type=int, default=TEACHER.max_length)
    parser.add_argument("--max_prompt_length", type=int, default=TEACHER.max_prompt_length)
    parser.add_argument("--epochs", type=float, default=TEACHER.n_epochs)
    parser.add_argument("--lr", type=float, default=TEACHER.lr)
    parser.add_argument("--batch_size", type=int, default=TEACHER.per_device_train_batch_size)
    parser.add_argument("--grad_accum", type=int, default=TEACHER.gradient_accumulation_steps)
    parser.add_argument("--subset", type=int, default=None,
                        help="Use only first N train rows (smoke test).")
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--eval_steps", type=int, default=200)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    print(f"[teacher] loading {args.data_dir}")
    train = pd.read_parquet(args.data_dir / "train_split.parquet")
    val = pd.read_parquet(args.data_dir / "val_split.parquet")
    if args.subset is not None:
        train = train.head(args.subset).copy()
        val = val.head(max(50, args.subset // 5)).copy()
    train = train.reset_index(drop=True)
    val = val.reset_index(drop=True)
    print(f"[teacher] train={len(train):,}  val={len(val):,}")

    tokenizer = GemmaTokenizerFast.from_pretrained(args.checkpoint)
    tokenizer.add_eos_token = True
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tok_cfg = TokenizeCfg(max_length=args.max_length, max_prompt_length=args.max_prompt_length)
    train_ds = encode_dataframe(train, tokenizer, tok_cfg)
    val_ds = encode_dataframe(val, tokenizer, tok_cfg)
    collator = PadCollator(tokenizer)

    model = build_model(args.checkpoint, TEACHER)
    model.config.pad_token_id = tokenizer.pad_token_id

    targs = TrainingArguments(
        output_dir=str(args.out_dir / "hf_trainer"),
        overwrite_output_dir=True,
        report_to="none",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=TEACHER.per_device_eval_batch_size,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        optim=TEACHER.optim_type,
        learning_rate=args.lr,
        warmup_steps=TEACHER.warmup_steps,
        fp16=TEACHER.fp16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        lr_scheduler_type="cosine",
        metric_for_best_model="log_loss",
        greater_is_better=False,
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # Save the LoRA adapter and tokenizer to a clean directory.
    final_dir = args.out_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    metrics = trainer.evaluate()
    with open(args.out_dir / "val_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Dump training log so plots.py can render the loss curve.
    log_path = args.out_dir / "trainer_log.json"
    with open(log_path, "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    print(f"[teacher] done; adapters -> {final_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
