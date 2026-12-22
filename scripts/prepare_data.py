#!/usr/bin/env python3
"""Prepare instruction data for LoRA fine-tuning. Stdlib only.

Reads JSONL with instruction/input/output, cleans whitespace, drops
empty/too-short/too-long rows, dedupes on (instruction, input), formats
a chat-style text field, splits train/val deterministically, writes
train.jsonl / val.jsonl and prints a quality report.
"""
import argparse, hashlib, json, os, random, re, sys
from collections import Counter

SYSTEM = "You are a QA engineer. Generate clear, numbered test cases covering happy path, boundary, negative and edge cases."

def clean(text):
    return re.sub(r"\s+", " ", (text or "")).strip()

def format_text(instruction, inp, output):
    user = instruction if not inp else f"{instruction}\n\n{inp}"
    return (f"<|system|>\n{SYSTEM}\n<|user|>\n{user}\n"
            f"<|assistant|>\n{output}<|end|>")

def load_rows(path):
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad

def prepare(rows, min_output_chars=40, max_chars=4000):
    seen, kept, stats = set(), [], Counter()
    for r in rows:
        ins, inp, out = clean(r.get("instruction")), clean(r.get("input")), clean(r.get("output"))
        if not ins or not out:
            stats["dropped_empty"] += 1; continue
        if len(out) < min_output_chars:
            stats["dropped_short_output"] += 1; continue
        if len(ins) + len(inp) + len(out) > max_chars:
            stats["dropped_too_long"] += 1; continue
        key = hashlib.sha256(f"{ins}\n{inp}".encode()).hexdigest()
        if key in seen:
            stats["dropped_duplicate"] += 1; continue
        seen.add(key)
        kept.append({"instruction": ins, "input": inp, "output": out,
                     "text": format_text(ins, inp, out)})
    stats["kept"] = len(kept)
    return kept, stats

def split(rows, val_ratio=0.15, seed=42):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    n_val = max(1, round(len(rows) * val_ratio)) if len(rows) > 1 else 0
    val = [rows[i] for i in idx[:n_val]]
    train = [rows[i] for i in idx[n_val:]]
    return train, val

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="examples/qa_cases.jsonl")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    rows, bad = load_rows(args.input)
    kept, stats = prepare(rows)
    if not kept:
        print("No usable rows after cleaning.", file=sys.stderr); return 1
    train, val = split(kept, args.val_ratio, args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    for name, data in [("train.jsonl", train), ("val.jsonl", val)]:
        with open(os.path.join(args.out_dir, name), "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r) + "\n")
    lens = [len(r["text"]) for r in kept]
    print(f"input rows: {len(rows)} (unparseable: {bad})")
    for k in sorted(stats):
        print(f"  {k}: {stats[k]}")
    print(f"train: {len(train)}  val: {len(val)}")
    print(f"text length chars: min {min(lens)} avg {sum(lens)//len(lens)} max {max(lens)}")
    print(f"wrote {args.out_dir}/train.jsonl and val.jsonl")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
