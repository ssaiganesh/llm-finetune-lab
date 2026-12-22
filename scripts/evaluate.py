#!/usr/bin/env python3
"""Compare base vs fine-tuned outputs. Stdlib only, eval-first.

Input: JSONL, one row per prompt:
  {"input": "...", "expected_keywords": ["lock", "15 minutes"],
   "base_output": "...", "adapter_output": "..."}
Scores each output: keyword coverage, format (numbered TC items),
length sanity. Prints a comparison table; --json writes raw scores.
No model is run here: generate outputs first (see train_lora.py --generate
notes in README), then score them. That keeps eval honest and reproducible.
"""
import argparse, json, re, sys

def keyword_score(output, keywords):
    if not keywords:
        return 1.0
    low = output.lower()
    return sum(1 for k in keywords if k.lower() in low) / len(keywords)

def format_score(output):
    """Reward numbered test cases like 'TC1:' and multiple cases."""
    cases = len(re.findall(r"\bTC\d+\s*:", output))
    if cases == 0:
        cases = len(re.findall(r"^\s*\d+[.)]\s", output, re.M))
    return min(cases / 5.0, 1.0)  # 5+ cases = full marks

def length_score(output, lo=80, hi=2000):
    n = len(output.strip())
    if n < lo:
        return n / lo
    if n > hi:
        return max(0.0, 1 - (n - hi) / hi)
    return 1.0

def score_output(output, keywords):
    k, f, l = keyword_score(output, keywords), format_score(output), length_score(output)
    return {"keyword": round(k, 3), "format": round(f, 3),
            "length": round(l, 3), "total": round(0.5 * k + 0.35 * f + 0.15 * l, 3)}

def evaluate(rows):
    results = []
    for r in rows:
        kw = r.get("expected_keywords", [])
        results.append({
            "input": r.get("input", "")[:80],
            "base": score_output(r.get("base_output", ""), kw),
            "adapter": score_output(r.get("adapter_output", ""), kw),
        })
    def avg(side, metric):
        return round(sum(x[side][metric] for x in results) / len(results), 3) if results else 0.0
    summary = {side: {m: avg(side, m) for m in ["keyword", "format", "length", "total"]}
               for side in ["base", "adapter"]}
    summary["adapter_wins"] = sum(1 for x in results if x["adapter"]["total"] > x["base"]["total"])
    summary["n"] = len(results)
    return results, summary

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="JSONL with base_output and adapter_output")
    ap.add_argument("--json", help="optional path to write raw scores")
    args = ap.parse_args(argv)
    rows = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    if not rows:
        print("No rows.", file=sys.stderr); return 1
    results, summary = evaluate(rows)
    print(f"{'metric':<10} {'base':>8} {'adapter':>8}")
    for m in ["keyword", "format", "length", "total"]:
        print(f"{m:<10} {summary['base'][m]:>8} {summary['adapter'][m]:>8}")
    print(f"adapter wins {summary['adapter_wins']}/{summary['n']} prompts")
    if args.json:
        json.dump({"summary": summary, "results": results}, open(args.json, "w"), indent=2)
        print(f"wrote {args.json}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
