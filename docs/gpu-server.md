# Running on a Linux GPU server

You need Linux, a working NVIDIA driver, internet access and about 40 GB of free disk space
(estimate). Check with `nvidia-smi` and `df -h .`.

## Steps

```bash
bash scripts/setup_gpu.sh     # creates .venv (training) and .venv-vllm (vLLM)

.venv/bin/text2sql prepare
.venv-vllm/bin/text2sql evaluate --name base
.venv/bin/text2sql train
.venv/bin/text2sql merge
.venv-vllm/bin/text2sql evaluate --name finetuned --model outputs/merged

source .venv-vllm/bin/activate
bash scripts/serve.sh         # keep this running
.venv/bin/text2sql app --vllm-url http://127.0.0.1:8000/v1    # in a second terminal
```

To open the page from your laptop, run `ssh -L 7860:127.0.0.1:7860 USER@SERVER` and visit
http://localhost:7860. Use `tmux` for long steps, so a dropped connection doesn't stop them.

The server speaks the OpenAI API on port 8000. The model names are `base` and `text2sql`. See
[vllm.md](vllm.md) for its settings and Docker setup, and [benchmark.md](benchmark.md) to measure its
speed.

## Sharing a GPU

Qwen3-0.6B needs roughly 4 to 5 GB of **free** memory. Check `nvidia-smi` before each step, and
don't stop processes that aren't yours. Cap your own use with a share of the whole GPU or MIG
slice. On 40 GB, 0.12 is about 5 GB:

```bash
.venv-vllm/bin/text2sql evaluate --name base --gpu-fraction 0.12
.venv/bin/text2sql train --gpu-fraction 0.12
bash scripts/serve.sh adapter --gpu-memory-utilization 0.12
```

## A larger model

Qwen3-4B should score higher and needs about 12 GB. Pass `--model Qwen/Qwen3-4B` to `evaluate`
(base run), `train` and `merge`, and start the server with
`MODEL=Qwen/Qwen3-4B bash scripts/serve.sh`.

## Common problems

| Problem | Fix |
|---|---|
| Out of memory while training | Add `--batch-size 1 --grad-accum 16` |
| vLLM runs out of memory | Lower `--gpu-memory-utilization`, or add `--max-model-len 1024` |
| vLLM fails with the adapter | `bash scripts/serve.sh merged` (the page then shows only the fine-tuned model) |
