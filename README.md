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
generate on held-out prompts: base model vs adapter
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

Then generate base vs adapter outputs on prompts the model never trained on,
save them as JSONL (`input`, `expected_keywords`, `base_output`,
`adapter_output`), and score:

```bash
python scripts/evaluate.py --input outputs/comparison.jsonl
```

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

Not yet run. No training results are claimed in this repo until a real run is
scored on held-out prompts. Template to fill after the first run:

| Run | Date | Base model | Train examples | Base score | Adapter score | Adapter wins |
|---|---|---|---|---|---|---|
| 1 | TBD | Qwen2.5-1.5B-Instruct | TBD | TBD | TBD | TBD |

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
