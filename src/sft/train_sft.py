"""QLoRA SFT entrypoint for the Vietnamese chatbot.

Designed for Kaggle GPU. ``--prepare-only`` performs data validation without
loading torch/Unsloth, making it safe to run as a notebook smoke test.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .dataset import BASE_MODEL_ID, DatasetConfig, prepare_dataset, tokenize_split


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=os.getenv("SFT_DATASET", "5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca"))
    p.add_argument("--model", default=os.getenv("SFT_BASE_MODEL", BASE_MODEL_ID))
    p.add_argument("--output-dir", default="outputs/sft")
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--gradient-accumulation-steps", type=int, default=2)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--smoke-test", action="store_true", help="Run one training step on the first 32 examples")
    return p


def main() -> None:
    args = build_parser().parse_args()
    prepared = prepare_dataset(
        DatasetConfig(source=args.source, processed_dir=args.processed_dir, max_seq_length=args.max_seq_length)
    )
    if args.prepare_only:
        print(json.dumps(prepared["manifest"], ensure_ascii=False, indent=2))
        return
    try:
        import torch
        from datasets import Dataset  # pyright: ignore[reportMissingImports]
        from transformers import TrainingArguments
        from trl import SFTTrainer  # pyright: ignore[reportMissingImports]
        from unsloth import FastLanguageModel  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise RuntimeError("Install the Kaggle SFT dependencies: unsloth, transformers, datasets, trl, peft") from exc

    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if bf16 else torch.float16
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model, max_seq_length=args.max_seq_length, dtype=dtype, load_in_4bit=True
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
        use_rslora=True,
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    train_rows = prepared["splits"]["train"][:32] if args.smoke_test else prepared["splits"]["train"]
    val_rows = prepared["splits"]["validation"]
    train_tok, train_stats = tokenize_split(train_rows, tokenizer, args.max_seq_length)
    val_tok, val_stats = tokenize_split(val_rows, tokenizer, args.max_seq_length)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / "tokenization_stats.json").write_text(
        json.dumps({"train": train_stats, "validation": val_stats}, indent=2), encoding="utf-8"
    )
    train_ds, eval_ds = Dataset.from_list(train_tok), Dataset.from_list(val_tok)
    steps = 1 if args.smoke_test else args.max_steps
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=False,
        args=TrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=min(args.batch_size, 32),
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=1e-4,
            lr_scheduler_type="cosine",
            warmup_steps=max(1, int(steps * 0.05)),
            optim="paged_adamw_8bit",
            max_steps=steps,
            logging_steps=20,
            save_steps=50,
            save_total_limit=4,
            eval_strategy="steps",
            eval_steps=50,
            report_to="none",
            seed=42,
            fp16=not bf16,
            bf16=bf16,
            gradient_checkpointing=True,
        ),
    )
    result = trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    (Path(args.output_dir) / "run_config.json").write_text(
        json.dumps(
            vars(args)
            | {
                "bf16": bf16,
                "dtype": str(dtype),
                "effective_batch_size_per_gpu": args.batch_size * args.gradient_accumulation_steps,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(result)


if __name__ == "__main__":
    main()
