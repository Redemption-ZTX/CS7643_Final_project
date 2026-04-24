"""Shared hyperparameters and paths.

The intent is that every script reads `DEFAULTS` unless overriden on the CLI,
so changing a single constant here propagates consistently across baseline,
teacher, and student pipelines.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class TeacherCfg:
    checkpoint: str = "unsloth/gemma-2-9b-it-bnb-4bit"
    max_length: int = 3072
    max_prompt_length: int = 1024
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4  # effective batch 8
    per_device_eval_batch_size: int = 4
    n_epochs: int = 1
    lr: float = 2e-4
    warmup_steps: int = 20
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj"])
    freeze_layers: int = 16  # no adapters on layers 0..15 (42 layers total)
    total_layers: int = 42
    optim_type: str = "adamw_8bit"
    fp16: bool = True


@dataclass
class StudentCfg:
    checkpoint: str = "unsloth/gemma-2-2b-it-bnb-4bit"
    max_length: int = 3072
    max_prompt_length: int = 1024
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 2
    per_device_eval_batch_size: int = 8
    n_epochs: int = 2
    lr: float = 2e-4
    warmup_steps: int = 20
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj"])
    freeze_layers: int = 8  # 26 layers total in Gemma-2-2B
    total_layers: int = 26
    optim_type: str = "adamw_8bit"
    fp16: bool = True
    # KD-specific
    lambda_ce: float = 0.3        # weight on CE-with-hard-labels
    temperature: float = 2.0      # softens teacher distribution


@dataclass
class DataCfg:
    n_splits: int = 5
    val_fold: int = 0          # id % 5 == 0 goes to val (matches the published baseline)
    seed: int = 42
    add_swap: bool = True      # double dataset with swapped A/B


TEACHER = TeacherCfg()
STUDENT = StudentCfg()
DATA = DataCfg()
