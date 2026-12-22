#!/usr/bin/env python3
"""Generate base vs adapter outputs on held-out prompts. GPU required.

Loads the base model once (4-bit), attaches the LoRA adapter, then for
each held-out validation row generates twice with identical greedy
decoding: once with the adapter disabled (true base model) and once
with it enabled. Same weights, same prompt, same decoding, so the only
difference is the adapter. Writes JSONL in the format
scripts/evaluate.py expects:

  {"input": "...", "expected_keywords": [...],
   "base_output": "...", "adapter_output": "...",
   "reference_output": "..."}

Prompts use the exact format scripts/prepare_data.py trained on
(<|system|> / <|user|> / <|assistant|>), not the base model's chat
template, so generation matches training.

expected_keywords: taken from the val row if present, else derived
from the reference output (number/unit phrases plus salient words).
Derived keywords are a proxy; hand-written keywords written before
training are better. Pass --keywords-file with JSONL rows
{"input": "...", "expected_keywords": [...]} to override by input.

Usage (after training, on the GPU machine):
  python scripts/generate_comparison.py --config config.yaml
  python scripts/evaluate.py --input outputs/comparison.jsonl

  pip install transformers peft accelerate bitsandbytes pyyaml
"""
import argparse, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_data import SYSTEM
from train_lora import load_config, precision_for_capability, require

STOPWORDS = {
    "about", "after", "again", "before", "being", "below", "between",
    "correct", "during", "error", "invalid", "message", "shown", "shows",
    "test", "tests", "their", "there", "these", "thing", "those",
    "through", "under", "until", "valid", "value", "which", "while",
    "with", "within", "without",
}

def build_prompt(instruction, inp):
    """Prompt prefix exactly as prepare_data.format_text trained it."""
    user = instruction if not inp else f"{instruction}\n\n{inp}"
    return f"<|system|>\n{SYSTEM}\n<|user|>\n{user}\n<|assistant|>\n"

def derive_keywords(reference_output, cap=8):
    """Proxy expected keywords from the held-out reference output.

    Number/unit phrases first (boundaries are what test cases must
    cover), then salient content words in order of appearance.
    """
    text = reference_output or ""
    keywords, seen = [], set()
    def add(kw):
        kw = kw.strip().lower()
        if kw and kw not in seen and len(keywords) < cap:
            seen.add(kw)
            keywords.append(kw)
    for m in re.finditer(r"(?:s\$|\$)?\d+(?:\.\d+)?\s*(?:%|minutes?|mins?|hours?|days?|seconds?|attempts?|tries|items?|mb|gb|kb)?", text, re.I):
        phrase = re.sub(r"\s+", " ", m.group(0)).strip()
        if re.search(r"\d", phrase) and len(phrase) > 1:
            add(phrase)
    for word in re.findall(r"[A-Za-z][A-Za-z-]{4,}", text):
        w = word.lower()
        if w not in STOPWORDS:
            add(w)
    return keywords

def clean_generation(text):
    for marker in ["<|end|>", "<|user|>", "<|system|>", "<|assistant|>"]:
        text = text.split(marker)[0]
    return text.strip()

def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def comparison_row(row, base_output, adapter_output, keywords=None):
    return {
        "input": row.get("input") or row.get("instruction", ""),
        "expected_keywords": (keywords if keywords is not None
                              else row.get("expected_keywords")
                              or derive_keywords(row.get("output", ""))),
        "base_output": base_output,
        "adapter_output": adapter_output,
        "reference_output": row.get("output", ""),
    }

def generate(model, tok, prompt, max_new_tokens):
    import torch
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return clean_generation(tok.decode(new_tokens, skip_special_tokens=True))

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--val-file", help="held-out JSONL (default: config val_file)")
    ap.add_argument("--adapter-dir", help="adapter folder (default: config output_dir)")
    ap.add_argument("--output", default="outputs/comparison.jsonl")
    ap.add_argument("--keywords-file",
                    help="optional JSONL {input, expected_keywords} overrides")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, help="only generate for first N val rows")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate inputs and show prompts/keywords, no GPU needed")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    val_file = args.val_file or cfg["val_file"]
    adapter_dir = args.adapter_dir or cfg["output_dir"]
    if not os.path.exists(val_file):
        sys.exit(f"Held-out file not found: {val_file}. "
                 "Run scripts/prepare_data.py first.")
    rows = load_rows(val_file)
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        sys.exit(f"No rows in {val_file}.")
    overrides = {}
    if args.keywords_file:
        overrides = {r["input"]: r["expected_keywords"]
                     for r in load_rows(args.keywords_file)}
    prompts = [build_prompt(r.get("instruction", ""), r.get("input", ""))
               for r in rows]
    print(f"base model : {cfg['base_model']}")
    print(f"adapter    : {adapter_dir}")
    print(f"held-out   : {len(rows)} prompts from {val_file}")
    if args.dry_run:
        for row, prompt in zip(rows, prompts):
            kw = overrides.get(row.get("input")) or \
                row.get("expected_keywords") or derive_keywords(row.get("output", ""))
            print(f"\n--- prompt ---\n{prompt}--- keywords: {kw}")
        print("\nDry run OK. No generation started.")
        return 0
    if not os.path.isdir(adapter_dir):
        sys.exit(f"Adapter folder not found: {adapter_dir}. "
                 "Train first: python scripts/train_lora.py --config config.yaml")

    torch = require("torch")
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found. Run this on the same Colab/Kaggle GPU "
                 "session type used for training.")
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    major, minor = torch.cuda.get_device_capability(0)
    precision = precision_for_capability(major, minor)
    compute_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    print(f"GPU        : {torch.cuda.get_device_name(0)} "
          f"(compute capability {major}.{minor}) -> {precision}")
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=compute_dtype)
    base = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"], quantization_config=quant, device_map="auto",
        torch_dtype=compute_dtype)
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()

    results = []
    for i, (row, prompt) in enumerate(zip(rows, prompts), 1):
        with model.disable_adapter():
            base_output = generate(model, tok, prompt, args.max_new_tokens)
        adapter_output = generate(model, tok, prompt, args.max_new_tokens)
        kw = overrides.get(row.get("input"))
        results.append(comparison_row(row, base_output, adapter_output, kw))
        print(f"[{i}/{len(rows)}] base {len(base_output)} chars, "
              f"adapter {len(adapter_output)} chars")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {args.output} ({len(results)} rows)")
    print(f"Next: python scripts/evaluate.py --input {args.output}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
