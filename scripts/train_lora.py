#!/usr/bin/env python3
"""LoRA fine-tune a small open model on prepared instruction data.

Requires a GPU (free Colab/Kaggle T4 is enough for 1-3B models in 4-bit).
Heavy deps are imported lazily with clear errors so this file can be read
and linted anywhere:

  pip install transformers peft trl datasets accelerate bitsandbytes pyyaml

Usage:
  python scripts/prepare_data.py
  python scripts/train_lora.py --config config.yaml
"""
import argparse, os, sys

def require(module, pip_name=None):
    try:
        return __import__(module)
    except ImportError:
        sys.exit(f"Missing dependency '{module}'. Install with:\n"
                 f"  pip install {pip_name or module}\n"
                 "Full set: pip install transformers peft trl datasets accelerate bitsandbytes pyyaml")

def load_config(path):
    yaml = require("yaml", "pyyaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)

def precision_for_capability(major, minor=0):
    """Pick training precision from CUDA compute capability.

    bf16 needs Ampere or newer (compute capability >= 8.0). Older GPUs
    such as the Tesla T4 (7.5, Turing) have no bf16 tensor cores, so
    hard-coding bf16 there is wrong: use fp16 instead. Found the hard
    way on a real free-Colab T4 run, 22 Dec 2026.
    Returns "bf16" or "fp16".
    """
    return "bf16" if (major, minor) >= (8, 0) else "fp16"

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate config and data paths without training")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    for key in ["base_model", "train_file", "val_file", "output_dir"]:
        if key not in cfg:
            sys.exit(f"config missing '{key}'")
    for f in [cfg["train_file"], cfg["val_file"]]:
        if not os.path.exists(f):
            sys.exit(f"Data file not found: {f}. Run scripts/prepare_data.py first.")
    print(f"base model : {cfg['base_model']}")
    print(f"train/val  : {cfg['train_file']} / {cfg['val_file']}")
    print(f"LoRA       : r={cfg.get('lora_r', 16)} alpha={cfg.get('lora_alpha', 32)} "
          f"epochs={cfg.get('epochs', 3)} lr={cfg.get('learning_rate', 2e-4)}")
    if args.dry_run:
        print("Dry run OK. No training started.")
        return 0

    torch = require("torch")
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found. Use the Colab notebook "
                 "(notebooks/finetune_colab.ipynb) or a Kaggle GPU session. "
                 "CPU training of even a 1B model is impractically slow.")
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    major, minor = torch.cuda.get_device_capability(0)
    precision = precision_for_capability(major, minor)
    use_bf16 = precision == "bf16"
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"GPU        : {torch.cuda.get_device_name(0)} "
          f"(compute capability {major}.{minor}) -> {precision}")
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=compute_dtype)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"], quantization_config=quant, device_map="auto",
        torch_dtype=compute_dtype)
    model.config.use_cache = False
    data = load_dataset("json", data_files={"train": cfg["train_file"],
                                            "validation": cfg["val_file"]})
    peft_cfg = LoraConfig(
        r=cfg.get("lora_r", 16), lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05), task_type="CAUSAL_LM",
        target_modules=cfg.get("target_modules",
                               ["q_proj", "k_proj", "v_proj", "o_proj"]))
    sft_cfg = SFTConfig(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=cfg.get("batch_size", 2),
        gradient_accumulation_steps=cfg.get("grad_accum", 8),
        num_train_epochs=cfg.get("epochs", 3),
        learning_rate=cfg.get("learning_rate", 2e-4),
        logging_steps=5, save_strategy="epoch", eval_strategy="epoch",
        bf16=use_bf16, fp16=not use_bf16,
        report_to=[], dataset_text_field="text",
        max_length=cfg.get("max_length", 1024))
    trainer = SFTTrainer(model=model, args=sft_cfg, train_dataset=data["train"],
                         eval_dataset=data["validation"], peft_config=peft_cfg,
                         processing_class=tok)
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tok.save_pretrained(cfg["output_dir"])
    print(f"Adapter saved to {cfg['output_dir']}")
    print("Next: python scripts/generate_comparison.py --config config.yaml")
    print("then: python scripts/evaluate.py --input outputs/comparison.jsonl")
    print("Do not ship on vibes.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
