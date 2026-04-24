"""H3: Knowledge distillation from the fine-tuned 9B teacher into a 2B student.

Loss:
    L_total = lambda_ce * CE(y, p_student)
            + (1 - lambda_ce) * T^2 * KL(softmax(z_teacher / T) || softmax(z_student / T))

The teacher is evaluated **once** ahead of time (see generate_soft_labels.py)
and its probabilities are loaded from disk; this avoids keeping the 9B teacher
in memory while training the student.

Usage:
    python training/train_student.py \
        --data_dir ./artifacts/data \
        --soft_labels_train ./artifacts/teacher/soft_labels_train.npy \
        --out_dir ./artifacts/student \
        --lambda_ce 0.3 --temperature 2.0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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
from utils.config import STUDENT  # noqa: E402
from training._dataset import PadCollator, TokenizeCfg, encode_dataframe  # noqa: E402


def build_student(checkpoint: str, cfg):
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


class DistillationTrainer(Trainer):
    """Adds a soft-label KL term to the HF Trainer loss."""

    def __init__(self, *args, lambda_ce: float = 0.3, temperature: float = 2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_ce = lambda_ce
        self.temperature = temperature

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        teacher_prob = inputs.pop("teacher_prob", None)
        labels = inputs["labels"]
        outputs = model(**inputs)
        student_logits = outputs.logits[:, :2].float()

        ce = F.cross_entropy(student_logits, labels)

        if teacher_prob is not None:
            teacher_prob = teacher_prob.to(student_logits.device).float()
            teacher_prob = torch.clamp(teacher_prob, min=1e-7, max=1 - 1e-7)
            # Recover teacher logits up to a constant by taking log-prob.
            teacher_logits = torch.log(teacher_prob)
            T = self.temperature
            student_logp = F.log_softmax(student_logits / T, dim=-1)
            teacher_p = F.softmax(teacher_logits / T, dim=-1)
            kd = F.kl_div(student_logp, teacher_p, reduction="batchmean") * (T * T)
            loss = self.lambda_ce * ce + (1.0 - self.lambda_ce) * kd
        else:
            loss = ce

        return (loss, outputs) if return_outputs else loss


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
    parser.add_argument("--soft_labels_train", type=Path, default=None,
                        help="Optional teacher probabilities aligned row-by-row with train_split.parquet.")
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--checkpoint", default=STUDENT.checkpoint)
    parser.add_argument("--max_length", type=int, default=STUDENT.max_length)
    parser.add_argument("--max_prompt_length", type=int, default=STUDENT.max_prompt_length)
    parser.add_argument("--epochs", type=float, default=STUDENT.n_epochs)
    parser.add_argument("--lr", type=float, default=STUDENT.lr)
    parser.add_argument("--batch_size", type=int, default=STUDENT.per_device_train_batch_size)
    parser.add_argument("--grad_accum", type=int, default=STUDENT.gradient_accumulation_steps)
    parser.add_argument("--lambda_ce", type=float, default=STUDENT.lambda_ce)
    parser.add_argument("--temperature", type=float, default=STUDENT.temperature)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--save_steps", type=int, default=300)
    parser.add_argument("--eval_steps", type=int, default=300)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    train = pd.read_parquet(args.data_dir / "train_split.parquet").reset_index(drop=True)
    val = pd.read_parquet(args.data_dir / "val_split.parquet").reset_index(drop=True)

    soft_train = None
    if args.soft_labels_train is not None:
        soft_train = np.load(args.soft_labels_train)

    if args.subset is not None:
        train = train.head(args.subset).copy()
        val = val.head(max(50, args.subset // 5)).copy()
        if soft_train is not None:
            soft_train = soft_train[:args.subset]

    if soft_train is not None:
        assert len(soft_train) == len(train), (
            f"soft labels ({len(soft_train)}) must match train rows ({len(train)})."
        )

    tokenizer = GemmaTokenizerFast.from_pretrained(args.checkpoint)
    tokenizer.add_eos_token = True
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tok_cfg = TokenizeCfg(max_length=args.max_length, max_prompt_length=args.max_prompt_length)
    train_ds = encode_dataframe(train, tokenizer, tok_cfg, soft_labels=soft_train)
    val_ds = encode_dataframe(val, tokenizer, tok_cfg)

    model = build_student(args.checkpoint, STUDENT)
    model.config.pad_token_id = tokenizer.pad_token_id

    targs = TrainingArguments(
        output_dir=str(args.out_dir / "hf_trainer"),
        overwrite_output_dir=True,
        report_to="none",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=STUDENT.per_device_eval_batch_size,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        optim=STUDENT.optim_type,
        learning_rate=args.lr,
        warmup_steps=STUDENT.warmup_steps,
        fp16=STUDENT.fp16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        lr_scheduler_type="cosine",
        metric_for_best_model="log_loss",
        greater_is_better=False,
        load_best_model_at_end=True,
        remove_unused_columns=False,  # keep teacher_prob column
    )

    trainer = DistillationTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=PadCollator(tokenizer),
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        lambda_ce=args.lambda_ce,
        temperature=args.temperature,
    )
    trainer.train()

    final_dir = args.out_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    metrics = trainer.evaluate()
    run_info = {
        "lambda_ce": args.lambda_ce,
        "temperature": args.temperature,
        "soft_labels_used": bool(args.soft_labels_train),
        "val_metrics": metrics,
    }
    with open(args.out_dir / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)
    with open(args.out_dir / "trainer_log.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    print(f"[student] done; adapters -> {final_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
