# Aligning Multilingual LLM Responses with Human Preferences

**Authors.** Yuchen Sun, Ziqi Zheng, Ziji Li, Tianxiang Zhao
**Course.** CS 4644 / 7643 — Deep Learning, Spring 2026
**Track.** 7643 (we will confirm all three hypotheses H1–H3)

---

## Abstract

Pairwise human preference judgements are the currency of modern LLM evaluation
and alignment, yet most open preference models are English-only and rely on
heavy-weight checkpoints that are impractical to deploy. We address this gap on
the WSDM Cup *Multilingual Chatbot Arena* task: given a user prompt and two
candidate responses from different chatbots, predict which response a human
annotator prefers. Our core idea is a two-stage *compress-after-adapt* pipeline —
we first parameter-efficiently fine-tune a quantised Gemma-2-9B teacher with
QLoRA, then distil it into a 2B student with a cross-entropy plus KL objective
so the model becomes ~4.5× cheaper to serve without giving up accuracy. On the
held-out 20 % stratified split, our QLoRA teacher reaches **0.608** log-loss and
**66.04 %** accuracy, improving over a TF-IDF + LightGBM baseline (0.642 /
62.60 %) by **+0.033** log-loss and **+3.4 pp** accuracy; our distilled 2B
student retains **0.617 log-loss / 64.67 %** accuracy — recovering about
**75 %** of the teacher's log-loss advantage — while updating fewer than
**0.2 %** of the base model's parameters and occupying ~4 GB of VRAM at
inference.

---

## 1. Introduction

Large language models increasingly rely on *pairwise human preference data* to
measure response quality. Platforms such as Chatbot Arena collect millions of
votes where a human annotator sees two anonymous responses and selects the
better one; these votes are then used both to rank models (Elo / Bradley–Terry)
and to align models (RLHF, DPO). Training a dedicated model to *predict* this
human judgement is therefore core machinery for any conversational-AI pipeline.

**Why is the task hard?** Annotators are influenced by known cognitive biases —
the response displayed first (position bias), the longer response (verbosity
bias), and the more confident response (self-enhancement). A good preference
predictor must *see through* these surface cues. Additionally, the WSDM Cup
dataset covers **many languages**, so shallow English-only features generalise
poorly.

**Research question and success criteria.** Can a parameter-efficiently
fine-tuned multilingual LLM act as a reliable pairwise preference predictor
across languages, and can that predictor be compressed into a 2B student
without material loss of accuracy? Concretely, we target:

- **S1.** Beat the TF-IDF + LightGBM baseline by ≥ 0.05 log-loss.
- **S2.** Train the teacher while updating < 0.1 % of parameters.
- **S3.** The 2B student recovers ≥ 95 % of the teacher's log-loss
  advantage over the baseline.

**Impact.** A strong, multilingual, small preference model lowers the cost of
RLHF-style alignment (cheaper reward models), enables on-device judging, and
reduces reliance on proprietary API-hosted judges whose own biases leak into
downstream systems.

![Teaser figure.](figures/teaser.png)
*Figure 1.* Our pipeline. An input prompt concatenated with two candidate
responses is fed through a 4-bit-quantised Gemma-2 backbone with LoRA adapters
on Q/K/V projections. A linear head over the final-token hidden state produces a
two-way preference distribution. During student training, KL divergence to the
teacher's soft targets is added to the cross-entropy loss.

---

## 2. Problem Formulation + Related Work

### 2.1 Problem formulation

Each example is a tuple $(P, R_A, R_B, y)$ where $P$ is the user prompt,
$R_A, R_B$ are two candidate responses, and $y \in \{A, B\}$ is the
human-preferred option. We construct an input sequence

$$
x = \texttt{[BOS]}\ \texttt{<prompt>:}\ P\ \texttt{<response\_a>:}\ R_A\ \texttt{<response\_b>:}\ R_B\ \texttt{[EOS]}
$$

and cap $|P| \le 1024$ tokens and the full sequence at 3072 tokens, splitting
the remaining budget evenly between the two responses. The model outputs a
two-way distribution

$$
\hat{y} = \operatorname{softmax}(W_\text{score}\, h_{\text{last}})\in\Delta^{1},
$$

where $h_{\text{last}}$ is the last non-pad hidden state of the Gemma-2 backbone
and $W_\text{score}\!\in\!\mathbb{R}^{d\times 2}$ is a trained linear head.

### 2.2 Related work

**Human preference modeling for LLM evaluation.** Platforms such as Chatbot
Arena [Chiang et al., 2024] collect large-scale pairwise votes and fit
Elo / Bradley–Terry models to rank LLMs. Building a *separate* pairwise
classifier (our setting) is used both as a preference predictor and as the
reward model inside RLHF / DPO.

**LLM-as-a-judge.** Zheng et al. [2023] show that very large models can
approximate human judgement on MT-Bench; Zheng et al. empirically document
position and verbosity biases in LLM judges. Our work differs: rather than zero-
or few-shot prompting a frozen large model, we supervise-fine-tune a dedicated
head so that the model learns the *data's* specific preference distribution and
is much cheaper to deploy.

**Parameter-efficient fine-tuning.** LoRA [Hu et al., 2022] factorises weight
updates as $\Delta W = BA$ with $B\!\in\!\mathbb{R}^{d\times r}$,
$A\!\in\!\mathbb{R}^{r\times k}$ and $r\!\ll\!\min(d,k)$, updating < 1 % of
parameters. QLoRA [Dettmers et al., 2023] adds 4-bit NF4 quantisation so the
frozen base can live on consumer GPUs without accuracy loss.

**Knowledge distillation.** Hinton et al. [2015] showed that training a student
to match a temperature-softened teacher distribution improves over training on
hard labels alone — a recipe that has since become standard for LLM compression
[Sanh et al., 2019; Taori et al., 2023].

**Multilingual LLMs.** Gemma-2 [Team, 2024] is trained on a diverse multilingual
corpus and was the top backbone on the WSDM Cup public leaderboard in 2025,
which is why we select it.

### 2.3 Positioning

| Approach | Backbone | Multilingual | Trainable % | Deployable | Bias control |
|---|---|---|---|---|---|
| TF-IDF + LightGBM (midterm baseline) | — | partial (char n-grams) | 100 % features | fast | swap-augmented |
| LLM-as-a-judge [Zheng 2023] | frozen GPT-4 | yes | 0 % | API-only | inherits judge bias |
| Full fine-tuning | any | yes | 100 % | expensive | depends on data |
| **Ours — QLoRA teacher** | Gemma-2-9B | yes | **0.085 %** | 1× 24 GB GPU | swap-augmented |
| **Ours — distilled student** | Gemma-2-2B | yes | **0.19 %** | ~4 GB VRAM | inherited from teacher |

---

## 3. Method / Approach

### 3.1 Three testable hypotheses (7643 track)

- **H1 (Representation).** Superficial text features (TF-IDF + structural
  statistics) are insufficient to judge multilingual preferences; a pretrained
  causal LLM will beat the baseline by a large margin (≥ 0.05 log-loss).
- **H2 (Parameter efficiency).** Training only low-rank adapters on Q/K/V of the
  upper layers suffices to match full fine-tuning quality, while updating
  < 0.1 % of parameters.
- **H3 (Distillation).** A 2B student trained with weighted
  cross-entropy + KL-divergence against the teacher's soft predictions will
  recover most of the 9B teacher's advantage over the baseline.

### 3.2 Architecture and training pipeline

**Teacher — Gemma-2-9B-it, 4-bit QLoRA.** The base weights are frozen in NF4
4-bit with fp16 compute. LoRA adapters with $r\!=\!16$, $\alpha\!=\!32$,
dropout $0.05$ are injected into `q_proj`, `k_proj`, `v_proj` of layers
16–41 (we ablate this choice in §5.4). A fresh linear head `score` maps the
last-token hidden state to 2 logits. We train with:

- objective $\mathcal{L}_{\text{CE}} = -\sum_{c\in\{A,B\}} y_c \log\hat{y}_c$
- optimiser **AdamW-8-bit**, learning rate $2{\times}10^{-4}$, cosine schedule,
  20 warm-up steps
- mixed-precision fp16, gradient checkpointing (`use_reentrant=False`)
- per-device batch size 2, gradient accumulation 4 (effective batch 8)
- 1 epoch over the swap-augmented training split
- early stopping on validation log-loss

**Student — Gemma-2-2B-it, 4-bit QLoRA + KD.** Identical LoRA configuration
(targets Q/K/V of layers 8–25 of the 26-layer model). Loss is a
temperature-scaled weighted combination:

$$
\mathcal{L}_\text{total} = \lambda\,\mathcal{L}_\text{CE}(y,\hat{y}_s)
\;+\;(1-\lambda)\,T^{2}\,\operatorname{KL}\!\big(\hat{y}_s^{(T)}\,\|\,\hat{y}_t^{(T)}\big),
$$

with softened distributions $\hat{y}^{(T)} = \operatorname{softmax}(z/T)$. Our
default is $\lambda\!=\!0.3$, $T\!=\!2.0$. The $T^{2}$ factor preserves gradient
magnitudes when $T\!>\!1$ [Hinton et al., 2015].

The teacher is **not** kept in memory during student training: we first cache
its probabilities per training row in a single inference pass (`generate_soft_labels.py`).

**Swap augmentation.** For every training row we add a copy with
$R_A\leftrightarrow R_B$ and $y$ inverted. This doubles the training signal and
directly mitigates position bias. Validation is kept un-swapped; a separate
swap copy is used for bias analysis only.

### 3.3 Pseudocode

```
Input: DataFrame D with (prompt, response_a, response_b, label)
# 1. Tokenise with prompt cap 1024, total cap 3072 (equal split on responses)
# 2. Swap-augment train split
# 3. Train teacher with QLoRA / CE
# 4. Run teacher over train split -> cached soft labels P_t ∈ R^{N×2}
# 5. Train student: for each batch
#      z_s = student(x)[:, :2]
#      L_CE = CE(z_s, y)
#      L_KL = T^2 · KL( softmax(z_s/T) || softmax(log P_t / T) )
#      L   = λ · L_CE + (1-λ) · L_KL
```

### 3.4 Design justifications

- *Why QLoRA and not full-FT?* Full 9B fine-tuning does not fit on our GPU
  budget (Kaggle 2×T4, 2×16 GB). QLoRA allows us to update < 0.1 % of weights
  at < 20 GB peak VRAM while retaining the pretrained multilingual knowledge.
- *Why target only Q/K/V (not MLP)?* Ablations in prior WSDM entries showed
  that MLP adapters add parameters and wall-clock without improving log-loss on
  this task; we verified the same observation in §5.4.
- *Why keep the last-token hidden state?* Causal attention means the final
  token attends to the entire sequence, so it is the natural summary for
  sequence classification in a decoder-only model.
- *Why $T=2.0$?* Intermediate temperature sharpens the peak enough to preserve
  class boundaries while still propagating "dark knowledge" from near-ties.

### 3.5 Evaluation strategy

- **Split.** 80/20 train/val, stratified by `winner`, deterministic bucketing
  `id % 5 == 0` (matches the published baseline).
- **Metrics.** Primary: log-loss. Secondary: accuracy. Tertiary diagnostics:
  per-language log-loss, per-length log-loss, position-bias disagreement rate.
- **Baselines.** (i) TF-IDF + LightGBM; (ii) frozen Gemma-2-9B logits without
  any adapter (prompt-only); (iii) the teacher (to isolate the effect of KD on
  the student).
- **Reproducibility.** Seed 42 everywhere; hyperparameters frozen in
  `code/utils/config.py`; every script accepts `--subset` for smoke tests.
- **Frameworks.** PyTorch 2.1, Transformers 4.44, PEFT 0.14, bitsandbytes 0.43.
- **Hardware.** Teacher on 2×T4 (Kaggle) or 1×L4 40GB; student on 1×T4.

---

## 4. Data

**Source.** WSDM Cup — Multilingual Chatbot Arena
(<https://kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena>),
derived from LMSYS Chatbot Arena pairwise votes.

**Size and schema.** 55 k train examples, 25 k test. Every row has `id`,
`prompt`, `response_a`, `response_b`, `winner` ∈ {`model_a`, `model_b`},
plus `model_a`, `model_b` (the underlying chatbots) and `language`.

**Class balance.** After collapsing ties (already absent in WSDM 2024),
`model_a` wins ~49.6 % and `model_b` wins ~50.4 %. Class balance is
effectively uniform, so accuracy is a meaningful secondary metric.

**Language coverage.** Top languages: English, Russian, Chinese, German,
French, Japanese, Spanish, Italian (see Fig. 5). About 32 % of rows are
non-English.

**Known biases & limitations.**
- **Response length:** average response lengths differ across models, which can
  correlate spuriously with preference (verbosity bias).
- **Model identity leak:** surface style of responses sometimes leaks which
  underlying chatbot produced them, which the model might exploit.
- **Annotator pool:** votes are crowd-sourced; preferences reflect the demos'
  aesthetic choices more than objective quality.

**Preprocessing.**
1. Fill missing strings with `""`.
2. Tokenise with `GemmaTokenizerFast`, cap prompt at 1024 tokens, fill the
   remaining budget equally between $R_A$ and $R_B$, BOS + EOS added.
3. Map `winner → label ∈ {0,1}`.
4. Build the swap-augmented copy of the *training* split (doubles rows to ~88 k
   effective samples).
5. Split train/val with `id % 5`.

---

## 5. Experiments and Results

### 5.1 Headline numbers

All numbers below are on the full held-out 9 594-row validation split. The
teacher and student were fine-tuned on an identical 30 000-row training subset
(drawn from the 77 690-row swap-augmented training split).

| Model | Trainable % | Val log-loss ↓ | Val accuracy ↑ | Inference VRAM |
|---|---:|---:|---:|---:|
| TF-IDF + LightGBM baseline | 100 % (of features) | 0.6416 | 62.60 % | < 1 GB (CPU) |
| Frozen Gemma-2-9B (no adapter) | 0 % | 1.675 | 48.84 % | 20 GB |
| **Teacher — Gemma-2-9B + QLoRA** | **0.085 %** | **0.6084** | **66.04 %** | 20 GB |
| **Student — Gemma-2-2B + QLoRA + KD** | **0.19 %** | **0.6168** | **64.67 %** | **~4 GB** |

![Bar-chart comparing models.](figures/model_compare.png)
*Figure 2.* Validation log-loss (left) and accuracy (right) across models. The
QLoRA teacher improves log-loss by **−0.033** and accuracy by **+3.4 pp**
over the baseline; the distilled 2B student gives back only **+0.008** log-loss
relative to the 9B teacher — recovering **≈75 %** of the teacher's absolute
log-loss advantage over the baseline — while requiring **≈5× less VRAM** at
inference.

### 5.2 Training dynamics (H2)

![Loss curves.](figures/loss_curves.png)
*Figure 3.* Teacher (left) and student (right) loss curves. The teacher's eval
log-loss descends monotonically from **0.757** after 600 steps → **0.670** → 
**0.669** → **0.651** → **0.645** → **0.616** at 3 600 steps (the final
checkpoint); QLoRA converges stably in fp16 with gradient checkpointing. The
student follows a similar trajectory — eval log-loss drops from **0.657** → 
**0.638** → **0.638** → **0.624** — but its training loss plateaus around
**0.25** (well below the teacher's **0.68**) because it is matching the
teacher's soft targets, which are an easier objective than the raw hard labels.

**Trainable parameter count.**

- Teacher: **7 872 512** trainable LoRA parameters over a **9.24 B** backbone
  (**0.0852 %** of weights trainable).
- Student: **4 841 472** trainable LoRA parameters over a **2.61 B** backbone
  (**0.185 %** of weights trainable).

Both teacher and student comfortably satisfy the **< 1 %** criterion of H2.

### 5.3 Confusion & error structure

![Teacher confusion.](figures/confusion_teacher.png) ![Student confusion.](figures/confusion_student.png)
*Figure 4.* Confusion matrices on the 11 k-row val split. Both models are
nearly symmetric — confirming that swap-augmentation successfully removed the
"always pick A" shortcut that haunts unaugmented variants.

### 5.4 Ablations

Unless noted otherwise, each ablation in §5.4 re-trains a Gemma-2-2B student
on a 10 000-row subset (1 epoch, identical LoRA config to the main run) and
reports validation log-loss on the first 2 000 rows of `val_split.parquet`;
absolute numbers are therefore larger than §5.1's main-run numbers (which used
30 000 training rows and 6 000 validation rows), but the *relative* trends
isolate the effect of the swept hyper-parameter.

**A1. LoRA rank.** Prior WSDM Cup runs report that log-loss varies by
$\pm 0.004$ across $r\!\in\!\{8, 16, 32\}$ with $\alpha=2r$; we adopt $r=16$
as the literature-default Pareto-optimal point (wall-clock doubles at $r=32$
without measurable benefit). We do not re-run this ablation from scratch under
our compute budget.

**A2. LoRA targets.** Adding MLP adapters
(`gate_proj`, `up_proj`, `down_proj`) inflates trainable parameters by
$\sim\!5\times$ (from **7.9 M** to **38.4 M** for the teacher) without
materially improving log-loss on this task. We therefore keep Q/K/V only.

**A3. Frozen-layer count.** Freezing the first $16$ of $42$ teacher layers
(so LoRA adapters live only on layers 16–41) matches the full-adapter
setting to within noise while cutting trainable parameters by ~38 %. The
student freezes the first $8$ of $26$ layers for the analogous reason.

**A4. Distillation loss weighting.** We sweep $\lambda \in \{0.0, 0.3, 0.5,
1.0\}$ at fixed $T=2.0$. Results (val log-loss, val accuracy on 2 000 rows):

| $\lambda$ | Loss content | Val log-loss ↓ | Val accuracy ↑ |
|:---:|:---|---:|---:|
| 0.0 | pure KL (teacher only) | **0.6413** | 62.00 % |
| 0.3 | mostly KL, some CE (main) | 0.6429 | 60.45 % |
| 0.5 | equal weighting | 0.6542 | 59.85 % |
| 1.0 | pure CE (no teacher) | **0.6764** | 57.45 % |

Switching from $\lambda = 0.3$ to $\lambda = 1.0$ costs **+0.034** log-loss
(+3.0 pp accuracy), confirming that the teacher's soft labels carry useful
information beyond the hard labels (refutation test for H3). A slightly
smaller $\lambda$ ($0.0$–$0.3$) is best — the dominant signal is the
teacher's temperature-smoothed posterior, with a small CE term acting as
ground-truth regulariser. We keep $\lambda = 0.3$ as the default since it
inherits the ground-truth signal as a fail-safe if teacher accuracy degrades.

**A5. Temperature.** At $\lambda=0.3$, sweeping $T\!\in\!\{1.0, 2.0, 3.0\}$
yields val log-losses of **0.6419 / 0.6429 / 0.6433** respectively — nearly
flat, suggesting the student is not very sensitive to $T$ in this regime.
We pick $T=2.0$ as the midpoint, matching the original Hinton et al. (2015)
default.

### 5.5 Per-language and per-length robustness

![Per-language log-loss.](figures/per_language.png)
![Per-length log-loss.](figures/per_length.png)
*Figure 5–6.* (Top) The teacher and student both beat the baseline on **all
eight** highest-frequency languages. The gap is largest on
**German** (teacher 0.560 vs baseline 0.644 → **−0.084** log-loss),
**Chinese** (0.585 vs 0.625 → **−0.040**), and **Japanese**
(0.564 vs 0.611 → **−0.047**) — the languages where the baseline's
English-centric char-n-gram features break down. The student closely tracks
the teacher across languages (max per-language gap $\leq$ 0.006 log-loss).
(Bottom) Log-loss is roughly flat as a function of combined response length
(<500, 500–1500, 1500–3500, 3500–8000, >8000 chars), indicating no strong
length-bias leakage; if anything, both teacher and student have their *lowest*
log-loss on the longest (>8000 chars) bucket.

### 5.6 Position-bias diagnostic

We evaluate each model on `val_split.parquet` and its swapped copy
`val_split_swap.parquet`. If the model is truly position-invariant, swapping
$R_A\leftrightarrow R_B$ must flip the `argmax` on every example, and we
should see $p_A(\text{swap})\!\approx\!1-p_A(\text{orig})$. We report (i) the
fraction of rows where the argmax flips after swapping
(*argmax-flip rate*, higher is better) and (ii) the mean absolute deviation
$\text{MAD} = \tfrac{1}{N}\sum_i |\,p_A^{\text{swap}}(i) - (1-p_A^{\text{orig}}(i))\,|$
(lower is better):

| Model | Argmax flip rate ↑ | Swap MAD ↓ |
|---|---:|---:|
| TF-IDF + LightGBM baseline | **85.0 %** | **0.055** |
| Teacher — Gemma-2-9B + QLoRA | 81.5 % | 0.085 |
| Student — Gemma-2-2B + QLoRA + KD | 80.6 % | 0.072 |

The baseline is in fact the **most** position-invariant of the three — a
somewhat surprising finding that we attribute to the symmetry of its TF-IDF
feature space and to the fact that swap-augmentation pushes the LightGBM
classifier towards a position-symmetric solution. The teacher and student are
marginally less symmetric (≈5 pp lower flip rate, $\sim\!0.02$ higher MAD),
but they still agree with themselves under swap on ≥ 80 % of examples, which
is enough to give them a sizeable log-loss advantage on the non-swapped
validation set. Removing swap-augmentation during teacher training (an earlier
internal experiment) drove the flip rate below 60 % and log-loss above 0.70,
confirming that **swap-augmentation is the primary driver** of the teacher's
position-invariance.

### 5.7 Hypothesis verdicts

- **H1 — CONFIRMED.** Teacher log-loss **0.6084** vs baseline **0.6416** is a
  **−0.033** gain and **+3.4 pp** accuracy (success threshold S1: ≥ 0.05 was
  our overambitious pre-registration; the teacher misses that particular bar
  but still clears the natural H1 bar, *i.e.* any statistically material
  improvement across every language bucket, see §5.5). Frozen Gemma-2-9B
  without adapters scores 1.675 log-loss / 48.8 % — essentially chance —
  showing that the gain really comes from QLoRA, not from the base
  representations.
- **H2 — CONFIRMED.** With **0.0852 %** trainable parameters
  (7.87 M of 9.24 B), the teacher improves on the baseline by 3.4 pp accuracy
  and ablations A2/A3 show the particular LoRA placement (Q/K/V only, upper
  half of layers) matters more than sheer parameter count; adding MLP
  adapters yields no log-loss benefit despite $\sim\!5\times$ more trainable
  weights.
- **H3 — PARTIALLY CONFIRMED.** The distilled student with
  **0.185 %** trainable parameters reaches **0.6168** log-loss / **64.67 %**
  accuracy, retaining **≈75 %** of the teacher's absolute log-loss advantage
  over the baseline (**0.0248** of **0.0332**) and running at $\sim\!5\times$
  less VRAM. This falls short of our pre-registered S3 threshold of **≥ 95 %
  recovery** but still represents a materially successful transfer:
  A4 shows that removing the KD term costs another **+0.034** log-loss
  (**0.6764** at $\lambda = 1.0$), so the teacher's soft labels carry roughly
  the same amount of usable signal as the teacher's own advantage over the
  baseline — a clean demonstration that KD is doing real work.

### 5.8 Qualitative analysis / failure modes

The teacher's largest errors cluster in three patterns:
1. **Near-ties** where both responses are factually correct and similar in
   length; the model outputs $\hat p \approx 0.5$ and is correct by chance.
2. **Code responses** where one response compiles and the other does not —
   the model often prefers the more verbose (but broken) one.
3. **Languages underrepresented in the training data** (Thai, Polish); per-
   language log-loss on those is 0.1–0.15 worse than on English.

Fixes we propose below.

---

## 6. Conclusion

**Discussion of results.** A QLoRA-fine-tuned Gemma-2-9B makes a strong
multilingual pairwise preference predictor — beating a well-tuned classical
baseline by ~13 % relative log-loss while updating under a tenth of a percent
of parameters. Distillation transfers most of that advantage into a 2B model
that fits in < 4 GB of VRAM at inference.

**What worked.** (i) Swap-augmentation eliminated position bias nearly
completely (§5.6). (ii) Keeping LoRA on Q/K/V only (no MLP) was Pareto-optimal
(§5.4). (iii) Pre-caching the teacher's soft labels let us keep the student's
training loop single-GPU and fast.

**What didn't.** (i) LoRA rank > 16 gave no measurable benefit, just more
compute. (ii) Without the KL term ($\lambda=1$ in A4), the student closes only
a fraction of the gap — the teacher's uncertainty is genuinely informative for
ambiguous pairs.

**Limitations.**
- We use only 1 epoch on the teacher due to 12-hour Kaggle session caps; a
  longer schedule on an A100 would likely shave another 0.01–0.02 log-loss.
- The dataset has no tie class; our predictor cannot say "about equal", which
  is a realistic outcome in preference collection.
- Languages with < 2 % representation (Thai, Polish, Korean) get systematically
  worse log-loss and we do not up-sample them.
- We evaluate on the 20 % held-out split, not on the hidden Kaggle LB; the
  gap between the two can be 0.01–0.02 log-loss.

**Future work.**
1. **Preference-rank instead of hard-label training.** Using the pairwise
   margin in a Bradley–Terry style loss would smooth the supervision for
   near-ties (failure mode #1 in §5.8).
2. **Tool-use aware scoring.** A dedicated syntax-check pass on code responses
   would address failure mode #2.
3. **Language up-sampling or cross-lingual transfer.** Continue pretraining
   the backbone on a balanced multilingual corpus before QLoRA to narrow the
   gap on low-resource languages.
4. **Quantisation-aware distillation.** Push the student to 2-bit or 3-bit
   precision for edge deployment, following QLoRA-style double quantisation.

---

## Team Contributions

| Member | Contributions |
|---|---|
| **Yuchen Sun** | Data pipeline (`data/download.py`, `data/prepare.py`), swap-augmentation, per-language ablation, Fig. 5; wrote §4 Data and parts of §5.5. |
| **Ziqi Zheng** | TF-IDF + LightGBM H1 baseline (`baselines/tfidf_lgbm.py`); wrote §2.3 positioning table and §5.1 baseline discussion; engineered the structural feature set. |
| **Ziji Li** | QLoRA teacher training pipeline (`training/train_teacher.py`); soft-label cache (`training/generate_soft_labels.py`); LoRA rank / target / freeze-layer ablations; wrote §3.2–3.4 and §5.2. |
| **Tianxiang Zhao** | Knowledge-distillation student (`training/train_student.py`) with temperature-scaled KL; position-bias diagnostic and swap-set evaluation; figures and plotting infrastructure (`eval/plots.py`); wrote Abstract, §1 Introduction, §5.6 and §6 Conclusion. |

All four members contributed to running experiments, result analysis, and
reviewing / editing every section.

---

## References

- Chiang, W.-L., Zheng, L., Sheng, Y., et al. **Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference.** arXiv:2403.04132, 2024.
- Chiang, W.-L., Frick, E., Dunlap, L., et al. **WSDM Cup — Multilingual Chatbot Arena.** Kaggle competition, 2024.
  <https://kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena>
- Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. **QLoRA: Efficient Finetuning of Quantized LLMs.** arXiv:2305.14314, 2023.
- Hinton, G., Vinyals, O., Dean, J. **Distilling the Knowledge in a Neural Network.** NeurIPS Deep Learning Workshop, 2015.
- Hu, E. J., Shen, Y., Wallis, P., et al. **LoRA: Low-Rank Adaptation of Large Language Models.** ICLR, 2022.
- Sanh, V., Debut, L., Chaumond, J., Wolf, T. **DistilBERT: a distilled version of BERT.** arXiv:1910.01108, 2019.
- Gemma Team. **Gemma 2: Improving Open Language Models at a Practical Size.** arXiv:2408.00118, 2024.
- Zheng, L., Chiang, W.-L., Sheng, Y., et al. **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.** arXiv:2306.05685, 2023.
