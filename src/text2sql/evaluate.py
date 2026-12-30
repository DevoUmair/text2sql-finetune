"""Generate SQL for the test set, run it and count correct results.

text2sql evaluate --name base
text2sql evaluate --name finetuned --adapter outputs/adapter
"""

import argparse
import importlib.util
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

from text2sql.config import ADAPTER_NAME, BASE_MODEL, MAX_CONTEXT, MAX_NEW_TOKENS
from text2sql.database import score
from text2sql.prompts import extract_sql, read_jsonl, render_prompt

RESULTS = Path("evals")
EASY = {"basic SQL", "aggregation"}


def generate_vllm(args, build_prompts):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=args.model,
        dtype="half",
        gpu_memory_utilization=args.gpu_fraction,
        max_model_len=MAX_CONTEXT * (2 if args.few_shot else 1),
        enable_lora=bool(args.adapter),
        max_lora_rank=64,
    )
    lora = LoRARequest(ADAPTER_NAME, 1, str(Path(args.adapter).resolve())) if args.adapter else None
    prompts = build_prompts(llm.get_tokenizer())
    settings = SamplingParams(temperature=0, max_tokens=MAX_NEW_TOKENS)
    start = time.time()
    results = llm.generate(prompts, settings, lora_request=lora)
    seconds = time.time() - start
    tokens = sum(len(r.outputs[0].token_ids) for r in results)
    return [r.outputs[0].text for r in results], tokens, seconds


def generate_hf(args, build_prompts):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    prompts = build_prompts(tokenizer)
    texts, tokens, start = [], 0, time.time()
    for i in range(0, len(prompts), args.batch_size):
        batch = tokenizer(prompts[i : i + args.batch_size], return_tensors="pt", padding=True)
        batch = batch.to(device)
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        new = out[:, batch["input_ids"].shape[1] :]
        tokens += int((new != tokenizer.pad_token_id).sum())
        texts += tokenizer.batch_decode(new, skip_special_tokens=True)
        print(f"{len(texts)}/{len(prompts)}", flush=True)
    return texts, tokens, time.time() - start


def confidence_interval(correct, total):
    """95% Wilson interval, in percent."""
    z, p = 1.96, correct / total
    middle = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 100 / (1 + z * z / total)
    return [round((middle - spread) * scale, 1), round((middle + spread) * scale, 1)]


def print_table():
    header = (
        f"{'run':<18}{'engine':<8}{'questions':<10}{'n':>4}"
        f"{'correct %':>11}{'95% range':>16}{'valid %':>9}{'tok/s':>9}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for path in sorted(RESULTS.glob("*.json"), key=lambda f: f.stat().st_mtime):
        r = json.loads(path.read_text(encoding="utf-8"))
        interval = "{} - {}".format(*r["interval"])
        print(
            f"{r['name']:<18}{r['engine']:<8}{r['questions']:<10}{r['n']:>4}{r['accuracy']:>11}"
            f"{interval:>16}{r['valid']:>9}{r['tokens_per_second']:>9}"
        )


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="text2sql evaluate", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--name", required=True, help="label for this run in the results table")
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--adapter", help="folder with the trained LoRA adapter")
    p.add_argument("--engine", choices=["vllm", "hf"], help="default: vllm if it is installed, otherwise hf")
    p.add_argument("--few-shot", type=int, default=0, help="number of training examples to show")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument(
        "--hard", action="store_true", help="only joins, subqueries, window functions and set operations"
    )
    p.add_argument("--limit", type=int, help="only use the first N test examples")
    p.add_argument("--gpu-fraction", type=float, default=0.85, help="share of GPU memory vLLM reserves")
    p.add_argument("--batch-size", type=int, default=8, help="hf engine only")
    args = p.parse_args(argv)
    if args.engine is None:
        args.engine = "vllm" if importlib.util.find_spec("vllm") else "hf"

    test = read_jsonl(args.data / "test.jsonl")
    if args.hard:
        test = [t for t in test if t["complexity"] not in EASY]
    test = test[: args.limit]
    shots = read_jsonl(args.data / "train.jsonl")[: args.few_shot] if args.few_shot else []

    def build_prompts(tokenizer):
        return [render_prompt(tokenizer, t["schema"], t["question"], shots) for t in test]

    generate = generate_vllm if args.engine == "vllm" else generate_hf
    texts, tokens, seconds = generate(args, build_prompts)

    outcomes, by_complexity, failures = Counter(), defaultdict(Counter), []
    for example, text in zip(test, texts, strict=True):
        predicted = extract_sql(text)
        outcome = score(example["setup"], example["sql"], predicted)
        outcomes[outcome] += 1
        by_complexity[example["complexity"]][outcome] += 1
        if outcome != "correct":
            failures.append(
                {
                    "outcome": outcome,
                    "question": example["question"],
                    "schema": example["schema"],
                    "expected": example["sql"],
                    "predicted": predicted,
                }
            )

    n = len(test)
    result = {
        "name": args.name,
        "engine": args.engine,
        "model": args.model,
        "adapter": args.adapter,
        "few_shot": args.few_shot,
        "questions": "hard" if args.hard else "all",
        "n": n,
        "accuracy": round(100 * outcomes["correct"] / n, 1),
        "interval": confidence_interval(outcomes["correct"], n),
        "valid": round(100 * (n - outcomes["invalid_sql"]) / n, 1),
        "tokens_per_second": round(tokens / seconds, 1),
        "by_complexity": {
            k: {"n": sum(c.values()), "accuracy": round(100 * c["correct"] / sum(c.values()), 1)}
            for k, c in sorted(by_complexity.items())
        },
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{args.name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(RESULTS / f"{args.name}_failures.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in failures)

    for name, row in result["by_complexity"].items():
        print(f"{name:<22}{row['accuracy']:>6}%  ({row['n']} examples)")
    print_table()
    print(f"\nFailed examples: {RESULTS / (args.name + '_failures.jsonl')}")
