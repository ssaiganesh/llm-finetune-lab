# LLM Fine-tune Lab

Fine-tune a small open LLM with LoRA to do one job well, and prove it with
evaluation instead of vibes.

**Target task: QA test-case generation from requirements.** Give it a
requirement like "account locks after 5 failed logins for 15 minutes" and it
returns numbered test cases covering happy path, boundary, negative and edge
cases. This sits at the intersection of my QA background and AI engineering:
the model is only useful if a tester would actually keep its output.

## Why fine-tune at all?

Prompting a big model works, but it costs per call, varies in format, and
sends requirements to a third party. A small fine-tuned model runs locally or
cheaply, outputs a consistent format, and keeps data in-house. The trade-off
is upfront work: dataset quality decides everything.

## Pipeline

```
requirements + hand-written test cases (JSONL)
        |
        v
scripts/prepare_data.py     clean, dedupe, quality checks, train/val split
        |
        v
scripts/train_lora.py       LoRA adapter on a 1-3B open model (4-bit, T4 GPU)
        |
        v
scripts/generate_comparison.py  base vs adapter on held-out prompts
        |
        v
scripts/evaluate.py         keyword coverage + format + length scoring
        |
        v
ship only if adapter beats base on held-out data
```

## Quickstart

Data prep and evaluation run anywhere, stdlib only, no GPU:

```bash
python scripts/prepare_data.py --input examples/qa_cases.jsonl
python -m unittest discover -s tests -v
```

Training needs a GPU. Easiest path: open
`notebooks/finetune_colab.ipynb` in Google Colab, select a T4 runtime, run
top to bottom. Or locally with an NVIDIA GPU:

```bash
pip install transformers peft trl datasets accelerate bitsandbytes pyyaml
python scripts/train_lora.py --config config.yaml --dry-run   # validate first
python scripts/train_lora.py --config config.yaml
```

Then generate base vs adapter outputs on the held-out validation prompts
the model never trained on, and score them. Generation loads the base
model once, attaches the adapter, and decodes greedily twice per prompt:
adapter disabled (true base) and enabled, so the adapter is the only
difference:

```bash
python scripts/generate_comparison.py --config config.yaml
python scripts/evaluate.py --input outputs/comparison.jsonl
```

Training precision is selected from the GPU's CUDA compute capability:
bf16 on Ampere and newer (>= 8.0), fp16 on older cards such as the
Tesla T4 (7.5), which has no bf16 tensor cores.

## Honest GPU constraints

- Free Colab/Kaggle T4 (16 GB) handles a 1.5B model in 4-bit with LoRA
  comfortably, a 3B model with care. 7B+ needs paid GPU time or aggressive
  quantisation and small batches.
- Free sessions disconnect and cap runtime. Checkpoint per epoch (already
  configured) and keep runs short.
- CPU training is not realistic. This repo refuses to start without CUDA
  rather than pretending otherwise.
- The sample dataset has 24 hand-written examples. That proves the pipeline
  end to end; it does not produce a good model. Expect to need hundreds of
  quality examples minimum, thousands for a robust result. Data quality beats
  hyperparameters at this scale.

## Eval-first methodology

1. Write held-out prompts and expected keywords **before** training.
2. Score the base model first. That is the bar.
3. Train, generate adapter outputs on the same prompts, score identically.
4. Report both numbers, win rate, dataset size and base model. A negative
   result is a result: it usually means fix the data, not the learning rate.

`scripts/evaluate.py` scores keyword coverage (did it test the right things),
format (numbered TC cases a tester can paste into a test management tool) and
length sanity. It is a proxy, not a substitute for a human tester rating
usefulness, which is on the roadmap.

## Results

### Run 1: 22 Dec 2026, sample-data pipeline proof

First real run, on a free Google Colab Tesla T4. This was a proof that
the pipeline runs end to end on real hardware, **not a quality claim**:
24 hand-written sample rows is far too little data to produce a good
model, and no base vs adapter generation score is claimed from it.

| Item | Value |
|---|---|
| Date | 22 Dec 2026 |
| Hardware | Tesla T4, free Google Colab |
| Base model | Qwen/Qwen2.5-1.5B-Instruct, 4-bit NF4 |
| Adapter | LoRA r=16, alpha=32 |
| Data | 24 sample rows, split 20 train / 4 validation |
| Training | 3 epochs, 6 optimiser steps, 42 seconds |
| Train loss | 3.004 |
| Eval loss by epoch | 3.302, then 3.067, then 2.968 |
| Adapter artefact | Ephemeral Colab disk, not saved or published |

Eval loss fell each epoch, which shows the adapter was learning the
sample format. With 20 training examples that is all it shows. The run
also caught a real bug: training precision was hard-coded to bf16,
which the T4 (compute capability 7.5) does not support. Precision is
now selected by compute capability, bf16 at >= 8.0 and fp16 below,
in both training and generation.

### Run 2: 22 Dec 2026, rerun end to end with generation

Same setup as Run 1, rerun after the precision fix. The fp16 fix
worked with no patching: training ran clean on the T4. This time the
full loop completed, including base vs adapter generation on all 4
held-out prompts, scored with `scripts/evaluate.py`.

| Item | Value |
|---|---|
| Date | 22 Dec 2026 |
| Hardware | Tesla T4, free Google Colab |
| Base model | Qwen/Qwen2.5-1.5B-Instruct, 4-bit NF4 |
| Adapter | LoRA r=16, alpha=32 |
| Data | 24 sample rows, split 20 train / 4 validation |
| Train loss | 3.005 |
| Eval loss by epoch | 3.303, then 3.068, then 2.968 |
| Generation | 4/4 held-out prompts, base and adapter |

Scores, base vs adapter (higher is better):

| Metric | Base | Adapter |
|---|---|---|
| Keyword coverage | 0.312 | 0.250 |
| Format | 0.650 | 0.650 |
| Length | 0.747 | 0.899 |
| **Total** | **0.496** | **0.487** |
| Adapter wins | | 1 of 4 prompts |

Honest interpretation: the pipeline works end to end, and the adapter
did not beat the base model. 20 training rows is too small to beat a
strong instruction-tuned base model, and that is exactly what the
numbers show. Adapter outputs were shorter and closer to the target
length (length score 0.899 vs 0.747), so it did learn something
about the expected output shape, but keyword coverage dropped (0.250
vs 0.312), meaning it tested fewer of the right things. Format was
unchanged. Net: a small loss, 0.487 vs 0.496, winning 1 of 4 prompts.

This is a negative result and it is reported as one. It says fix the
data before touching hyperparameters: a 1.5B instruct model already
writes reasonable test cases zero-shot, so 20 examples of format
training mostly teach it to write less, not to test better.

Next steps, in order:

1. Larger dataset: 500+ quality examples from real (sanitised)
   requirements, keeping the same held-out eval set so runs stay
   comparable.
2. Only then, more epochs and a learning-rate sweep, since tuning on
   20 rows measures noise.
3. Human review alongside automatic scoring: a tester rating which
   output they would actually keep, because keyword coverage is a
   proxy and missed whatever the adapter may have gained in focus.

## Retargeting to another task

The pipeline is task-agnostic. To fine-tune for, say, support-reply drafting
or SQL generation: replace `examples/qa_cases.jsonl` with your own
instruction/input/output JSONL, update the system prompt in
`scripts/prepare_data.py`, adjust `expected_keywords` in your eval set, and
keep the same train/eval loop. Change `base_model` in `config.yaml` to any
small open instruct model you have a licence for.

## Layout

```
config.yaml                  model + LoRA + training settings
examples/qa_cases.jsonl      24 hand-written sample examples (sample data)
scripts/prepare_data.py      clean, dedupe, split (stdlib)
scripts/train_lora.py        LoRA training (transformers/peft/trl, GPU)
scripts/generate_comparison.py  base vs adapter generation (GPU)
scripts/evaluate.py          base vs adapter scoring (stdlib)
notebooks/finetune_colab.ipynb
tests/                       unittest for data prep and eval scoring
```

## Roadmap

- Grow dataset to 500+ examples from real (sanitised) requirements
- Human rating sheet alongside automatic scoring
- Compare 1.5B vs 3B base models and LoRA rank ablation
- GGUF export for local inference, latency benchmark
- DPO round on tester-preferred outputs

## Licence

MIT. Base model licences apply to any model you train or distribute.
