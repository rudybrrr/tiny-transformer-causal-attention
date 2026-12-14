# Tiny Transformer: Causal Attention

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rudhresh-r/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?logo=github&logoColor=white)](https://github.com/rudybrrr)

A small character-level transformer decoder built, tested and taken apart in one notebook. The work covers implementing attention with separate Q/K/V projections, proving the causal mask works, diagnosing a broken mask that passes standard checks, and running a pre-registered experiment on feed-forward width.

Built for ST1520 Generative AI with Large Language Models at Singapore Polytechnic (AY2026/27 Semester 2), starting from the module's Lab 3 `TinyTransformer`.

**Author:** Agne Rudhresh Ravichandran

![Validation loss, baseline vs narrower feed-forward variant](evidence/b1_validation_curves.png)

## The question

Does a small decoder actually need its feed-forward block at this scale? The experiment halves the feed-forward width (128 to 64, removing 4,160 parameters or 28.3% of the model) and asks whether validation loss on an unseen sentence template gets worse, better or stays the same. The hypothesis and decision rule were written down before training, following the view that feed-forward layers act as key-value memories (Geva et al., 2021).

## Data

The data is the module's Lab 3 template notices, such as "opening time for {room} lab is {hour}.", filled with 6 rooms and 6 hours.

- Training: 3 templates, 108 documents, 507 windows.
- Validation: 1 held-out template, 36 documents, 432 windows.
- Context length 24, vocabulary of 30 characters.

Because validation uses a template the model never sees, it tests generalisation to new wording, not memorisation.

## What this repo contains

| Part | What it does | Main result |
|---|---|---|
| A1. Implementation and tests | Adds `SeparateAttention` (three independent Q/K/V projections) and tests shapes, causality and the T = 1 boundary. | All 9 checks pass. Changing any input character moves earlier logits by exactly 0 with the mask on, and by 0.017 to 0.047 with it off. |
| A2. Fault diagnosis | Studies a `diagonal=0` causal mask that hides each position from itself. | Rows 1 to 3 still pass the three standard checks; a fourth check (`self_available`) catches every faulty row. The fault would stop training at update 1. |
| A3. Training and reload | Trains the baseline (seed 8881, 160 updates), retrains it and reloads the saved weights. | Bit-for-bit reproducible, reload logit difference 0. Validation loss bottoms out early (2.4894 at update 25) and rises to 3.2093, so the baseline overfits. |
| B1. Controlled experiment | Halves feed-forward width (128 to 64) under a decision rule fixed before training. | Lower validation loss (2.9384 vs 3.2093) on all 36 validation documents, 95% bootstrap interval of the difference [0.2414, 0.3005]. Most of the gap is consistent with the narrower model fitting more slowly. |
| B2. Architecture comparison | Compares the causal decoder with RNNs and CNNs on this task. | One attention step reaches any earlier position, where an RNN needs up to 23 updates and a kernel-3 CNN 12 layers. The hard limit is the 24-character window. |

## Results (B1)

| Measure | Baseline (FF 128) | Variant (FF 64) |
|---|---|---|
| Final validation loss | 3.2093 | 2.9384 |
| Final training loss | 0.2099 | 0.2467 |
| Best validation loss | 2.5654 | 2.3689 |
| Next-character accuracy | 44.23% | 47.55% |
| Held-out sentences generated correctly | 0/6 | 0/6 |

The variant is lower on all 36 validation documents. Comparing the two models at matched training loss shrinks the gap to 0.0151 (5.6%), so most of the difference is consistent with the narrower model fitting more slowly rather than generalising better. Knocking out the feed-forward block in the trained baseline lowers its validation loss to 2.9301, which points the same way: at this scale the block mostly stores training-template detail.

## Methods and tools

PyTorch, NumPy and Matplotlib. Unit-style checks on shapes and causality, a fault-injection study of the causal mask, fixed seeds with bit-for-bit retraining, a pre-registered hypothesis and decision rule, paired bootstrap intervals, matched-fit comparison, ablation (feed-forward knock-out) and attention-pattern plots.

## Repo structure

```
.
|-- README.md
|-- requirements.txt
|-- tiny-transformer-causal-attention.ipynb
`-- evidence/
    |-- results.json, *_checks.json      saved results and section checks
    |-- *.png                            charts used in the notebook
    |-- baseline.pt, baseline_config.json saved baseline weights and config
    |-- hypothesis.json, split.json      pre-registration and data split
    `-- evidence_manifest.json           size and SHA-256 of every evidence file
```

## Running it

```
pip install -r requirements.txt
```

Then run the notebook top to bottom on CPU. It writes everything it produces to `evidence/`, and the final cell re-reads each saved file, checks it against what the run produced, and records its size and SHA-256 in the manifest.

## Limitations

- The experiment's verdict holds for seed 8881. The bootstrap interval covers variation across 36 similar validation documents, not across seeds.
- Every evidence file is fingerprinted, so the charts and numbers in the notebook can be traced to the saved outputs.
- One held-out template, so the result says little about other kinds of new wording.
- The two models start from different initial weights, which is a confound the matched-fit comparison only partly removes.
- The task is synthetic, and the characters f and r never appear in training targets, which inflates validation loss for both models. Excluding them, the gap between the models is 0.3242.

## What I would test next

- Repeat the experiment over several seeds to see whether the verdict holds.
- Add a second held-out template.

## Coursework context

This is an individual coursework project. The settings (trace, seed and variant) were assigned per student by the brief and are fixed here as constants. This repo is a privacy-clean public version: the student ID, class and local file paths were removed, and the notebook keeps the outputs exactly as submitted.
