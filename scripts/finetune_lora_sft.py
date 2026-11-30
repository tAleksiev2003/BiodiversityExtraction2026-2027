#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: QLoRA SFT fine-tuning for our own extraction model
========================================================================================
- Concept & Goal:
    Fine-tunes an open instruct model (Qwen/Qwen2.5-7B-Instruct by default) on our
    SFT dataset (paper text -> gold JSON record) so the database conventions
    (sparsity, exact German enums, pairing, empty-is-valid) are INTERNALIZED in
    model weights instead of enforced by prompt rules. Runs on the Gruenau A100
    nodes with 4-bit QLoRA (fits any >= 12 GB GPU).
- How It Works:
    Loads the chat-format JSONL built by scripts/build_sft_dataset.py
    ("messages" rows), trains via TRL SFTTrainer with a 4-bit quantized base
    model + LoRA adapters (r=16, alpha=32, all linear modules), bf16 compute,
    cosine schedule. Saves the adapter + tokenizer to --out for the inference
    script (scripts/eval_finetuned_dev.py). Empty-field conventions come for
    free: ~50% of targets have empty ecosystem_type, ~78% empty services.
- Results on Dev Set:
    See the fine-tuning section in docs/experiment_log.md (pilot: 50 train
    papers -> 25 dev papers inference; full: 908 -> 100).
- Usage (on gruenau, inside the SFT venv):
    python3 scripts/finetune_lora_sft.py --data <train.jsonl> --out <adapter_dir> --epochs 3
========================================================================================
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="chat-format JSONL from build_sft_dataset.py")
    parser.add_argument("--out", required=True, help="output dir for the LoRA adapter")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=12288)
    parser.add_argument("--no-qlora", action="store_true", help="full bf16 LoRA instead of 4-bit (needs more VRAM)")
    args = parser.parse_args()

    quant = None
    if not args.no_qlora:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quant,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},  # single GPU: TRL training breaks on multi-GPU sharding
        attn_implementation="sdpa",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=LORA_TARGETS,
        task_type="CAUSAL_LM",
    )

    dataset = load_dataset("json", data_files=args.data, split="train")

    # TRL moves/rejects training arguments between versions — filter every kwarg
    # against the installed SFTConfig signature instead of hardcoding them.
    import inspect

    accepted = inspect.signature(SFTConfig.__init__).parameters
    config_kwargs = {
        "output_dir": args.out,
        "num_train_epochs": args.epochs,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "bf16": True,
        "gradient_checkpointing": True,
        "max_seq_length": args.max_len,
        "packing": False,
        "logging_steps": 5,
        "save_strategy": "no",
        "report_to": [],
        "seed": 42,
    }
    config = SFTConfig(**{k: v for k, v in config_kwargs.items() if k in accepted})

    trainer_kwargs = {"model": model, "train_dataset": dataset, "peft_config": lora, "args": config}
    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    if "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()
    trainer.save_model(args.out)  # saves the adapter
    tokenizer.save_pretrained(args.out)
    print(f"adapter saved to {args.out}")


if __name__ == "__main__":
    main()
