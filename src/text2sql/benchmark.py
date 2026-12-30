"""Measure speed: requests per second, time to first token and total response time.

    text2sql benchmark --name transformers --engine hf --requests 20
    text2sql benchmark --name vllm --concurrency 1 8 32 64

The first runs the model in this process, one request at a time. The second needs a running vLLM
server and sends requests from several simulated users at once. Results go to evals/benchmarks/.
"""

import argparse
import asyncio
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

from text2sql.config import ADAPTER_DIR, ADAPTER_NAME, BASE_MODEL, MAX_NEW_TOKENS
from text2sql.prompts import build_messages, read_jsonl, render_prompt

RESULTS = Path("evals/benchmarks")
WARMUP = 4


def percentile(values, percent):
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percent / 100 * len(ordered)) - 1)]


def summarize(samples, seconds, concurrency):
    """Each sample is (seconds to first token, total seconds, output tokens), or None if it failed."""
    done = [s for s in samples if s is not None]
    row = {"concurrency": concurrency, "requests": len(samples), "failed": len(samples) - len(done)}
    if done:
        first, total, tokens = zip(*done, strict=True)
        row |= {
            "requests_per_second": round(len(done) / seconds, 2),
            "tokens_per_second": round(sum(tokens) / seconds, 1),
            "first_token_ms": {p: round(1000 * percentile(first, p)) for p in (50, 95)},
            "response_ms": {p: round(1000 * percentile(total, p)) for p in (50, 95)},
        }
    return row


def gpu_info():
    """Name and memory in use for each GPU, or None without an NVIDIA driver."""
    if not shutil.which("nvidia-smi"):
        return None
    query = ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"]
    result = subprocess.run(query, capture_output=True, text=True)
    return result.stdout.strip().splitlines() if result.returncode == 0 else None


async def ask_server(client, model, example):
    start = time.perf_counter()
    first, tokens = None, 0
    stream = await client.chat.completions.create(
        model=model,
        messages=build_messages(example["schema"], example["question"]),
        temperature=0,
        max_tokens=MAX_NEW_TOKENS,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    async for chunk in stream:
        if first is None and chunk.choices and chunk.choices[0].delta.content:
            first = time.perf_counter() - start
        if chunk.usage:
            tokens = chunk.usage.completion_tokens
    total = time.perf_counter() - start
    return first or total, total, tokens


async def run_users(client, model, examples, concurrency):
    """Each simulated user sends its next request as soon as the previous one is answered."""
    from openai import OpenAIError

    queue, samples = iter(examples), []

    async def user():
        for example in queue:
            try:
                samples.append(await ask_server(client, model, example))
            except OpenAIError as error:
                print(f"Request failed: {error}", file=sys.stderr)
                samples.append(None)

    start = time.perf_counter()
    await asyncio.gather(*(user() for _ in range(concurrency)))
    return summarize(samples, time.perf_counter() - start, concurrency)


async def benchmark_server(args, examples, warmup):
    from openai import AsyncOpenAI

    rows = []
    async with AsyncOpenAI(base_url=args.url, api_key="not-needed", timeout=300, max_retries=0) as client:
        await run_users(client, args.model, warmup, WARMUP)
        for i, concurrency in enumerate(args.concurrency):
            # New questions for every level: vLLM caches prompts, so repeats would look too fast.
            part = examples[i * args.requests : (i + 1) * args.requests]
            rows.append(await run_users(client, args.model, part, concurrency))
            print(f"{concurrency} user(s) done", flush=True)
    return rows


def benchmark_hf(args, examples, warmup):
    import torch
    from transformers.generation.streamers import BaseStreamer

    from text2sql.backends import TransformersBackend

    class FirstToken(BaseStreamer):
        def __init__(self):
            self.calls, self.time = 0, None

        def put(self, value):
            self.calls += 1
            if self.calls == 2:  # the first call only passes in the prompt
                self.time = time.perf_counter()

        def end(self):
            pass

    adapter = args.adapter if args.model == ADAPTER_NAME else None
    backend = TransformersBackend(BASE_MODEL, adapter)

    def ask(example):
        start = time.perf_counter()
        prompt = render_prompt(backend.tokenizer, example["schema"], example["question"])
        inputs = backend.tokenizer(prompt, return_tensors="pt").to(backend.model.device)
        first = FirstToken()
        with torch.inference_mode():
            output = backend.model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, streamer=first
            )
        total = time.perf_counter() - start
        return first.time - start, total, output.shape[1] - inputs["input_ids"].shape[1]

    for example in warmup:
        ask(example)
    start = time.perf_counter()
    samples = [ask(example) for example in examples[: args.requests]]
    return [summarize(samples, time.perf_counter() - start, 1)]


def print_table():
    header = (
        f"{'run':<16}{'users':>6}{'failed':>8}{'req/s':>8}{'tok/s':>9}"
        f"{'first token p50/p95':>22}{'response p50/p95':>20}"
    )
    print("\n" + header + "\n" + "-" * len(header))
    for path in sorted(RESULTS.glob("*.json"), key=lambda f: f.stat().st_mtime):
        result = json.loads(path.read_text(encoding="utf-8"))
        for r in result["levels"]:
            line = f"{result['name']:<16}{r['concurrency']:>6}{r['failed']:>8}"
            if "requests_per_second" in r:
                first = "{} / {} ms".format(*r["first_token_ms"].values())
                total = "{} / {} ms".format(*r["response_ms"].values())
                line += f"{r['requests_per_second']:>8}{r['tokens_per_second']:>9}{first:>22}{total:>20}"
            print(line)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="text2sql benchmark", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--name", required=True, help="label for this run in the results table")
    p.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--model", choices=["base", ADAPTER_NAME], default=ADAPTER_NAME)
    p.add_argument("--requests", type=int, default=128, help="requests for each number of users")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32, 64], help="vllm engine only")
    p.add_argument("--url", default="http://127.0.0.1:8000/v1", help="vLLM server")
    p.add_argument("--adapter", default=ADAPTER_DIR, help="hf engine only")
    p.add_argument("--data", type=Path, default=Path("data"))
    args = p.parse_args(argv)
    if args.requests < 1 or min(args.concurrency) < 1:
        p.error("--requests and --concurrency must be at least 1")

    examples = read_jsonl(args.data / "test.jsonl") + read_jsonl(args.data / "validation.jsonl")
    warmup = read_jsonl(args.data / "train.jsonl")[:WARMUP]
    levels = len(args.concurrency) if args.engine == "vllm" else 1
    if levels * args.requests > len(examples):
        p.error(f"only {len(examples)} questions available: lower --requests to {len(examples) // levels}")

    if args.engine == "vllm":
        rows = asyncio.run(benchmark_server(args, examples, warmup))
    else:
        rows = benchmark_hf(args, examples, warmup)
    if all(r["failed"] == r["requests"] for r in rows):
        sys.exit("Every request failed. Is the server running?")

    result = {
        "name": args.name,
        "engine": args.engine,
        "model": args.model,
        "gpu": gpu_info(),
        "levels": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{args.name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print_table()
