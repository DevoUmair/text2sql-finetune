"""Fine-tune the base model with LoRA and save the adapter.

On an NVIDIA GPU the base model is loaded in 4-bit (QLoRA). Without one, training runs on the CPU.
"""

import argparse
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from text2sql.config import ADAPTER_DIR, BASE_MODEL, MAX_CONTEXT
from text2sql.prompts import read_jsonl, render_prompt


def load_split(path, tokenizer, limit):
    rows = read_jsonl(path)[:limit]
    return Dataset.from_list(
        [
            {
                "prompt": render_prompt(tokenizer, r["schema"], r["question"]),
                "completion": r["sql"] + tokenizer.eos_token,
            }
            for r in rows
        ]
    )


def main(argv=None):
    p = argparse.ArgumentParser(prog="text2sql train", description=__doc__)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", default=ADAPTER_DIR)
    p.add_argument("--limit", type=int, help="only use the first N training examples")
    p.add_argument("--validation-limit", type=int, help="only use the first N validation examples")
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--gpu-fraction", type=float, help="stop with an error above this share of GPU memory")
    p.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    p.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    args = p.parse_args(argv)

    gpu = torch.cuda.is_available()
    if gpu and args.gpu_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    # A T4 has no native bf16, so it falls back to fp16.
    bf16 = gpu and torch.cuda.is_bf16_supported(including_emulation=False)
    if not gpu:
        print("No NVIDIA GPU found: training on the CPU. This is slow, so use --limit.")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    load_args = {"dtype": torch.float32}
    if gpu:
        dtype = torch.bfloat16 if bf16 else torch.float16
        load_args = {
            "dtype": dtype,
            "device_map": {"": 0},
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            ),
        }
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_args)
    if gpu:
        model = prepare_model_for_kbit_training(model)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=load_split(args.data / "train.jsonl", tokenizer, args.limit),
        eval_dataset=load_split(args.data / "validation.jsonl", tokenizer, args.validation_limit),
        peft_config=LoraConfig(
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=0.05,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
        args=SFTConfig(
            output_dir=str(Path(args.out).parent / "checkpoints"),
            max_length=MAX_CONTEXT,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=0.03,  # below 1 means a share of all steps
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            gradient_checkpointing=True,
            bf16=bf16,
            fp16=gpu and not bf16,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=args.save_steps,
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to="wandb" if args.wandb else "none",
            seed=42,
        ),
    )
    trainer.model.print_trainable_parameters()
    trainer.train(resume_from_checkpoint=args.resume)
    print("Validation loss:", round(trainer.evaluate()["eval_loss"], 4))
    trainer.save_model(args.out)
    print("Adapter saved to", args.out)
