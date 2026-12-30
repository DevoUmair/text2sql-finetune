# Serving with vLLM

vLLM is optional. The app also runs the model by itself, one request at a time. Use vLLM when you
have an NVIDIA GPU and want to answer many requests at once.

## Why it is faster

- **Continuous batching:** new requests join the running batch as soon as there is room, so the GPU
  doesn't wait for one answer to finish before it starts the next.
- **PagedAttention:** the memory for each conversation (the KV cache) is stored in small pages, so
  less is wasted and more requests fit.
- **Prefix caching:** the start of the prompt, which is the same for every question, is computed once.

## How it fits together

```mermaid
flowchart LR
    U[Web page or REST API] --> V[vLLM server]
    V --> B[base: Qwen3-0.6B]
    V --> F[text2sql: Qwen3-0.6B + LoRA adapter]
```

One server hosts both models. The LoRA adapter (about 40 MB) is applied on top of the base model, so
the base weights are in GPU memory only once.

## What you need

- An NVIDIA GPU, T4 or newer, with about 5 GB of free memory
- Linux, or Windows with WSL 2. vLLM does not run on Windows directly
- The adapter in `outputs/adapter`. Train it, or download the published one:

```bash
pip install -e ".[app]" huggingface_hub
hf download UmairLafir/text2sql-qwen3-0.6b --local-dir outputs/adapter
```

## Start the server

**With Docker.** Install Docker and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
The vLLM image is a download of about 12 GB.

```bash
docker compose up
```

**Without Docker.** vLLM pins its own torch version, so give it a separate environment:

```bash
pip install uv
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python --torch-backend=auto -e ".[vllm]"

source .venv-vllm/bin/activate
bash scripts/serve.sh
```

**On Colab.** Run [notebooks/benchmark.ipynb](../notebooks/benchmark.ipynb), which starts the server
and measures it.

## Use it

Check that both models are listed:

```bash
curl http://127.0.0.1:8000/v1/models
```

Open the app with this server behind it:

```bash
text2sql app --vllm-url http://127.0.0.1:8000/v1
```

Or call it from Python with any OpenAI client:

```python
from openai import OpenAI

from text2sql.prompts import build_messages

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")
reply = client.chat.completions.create(
    model="text2sql",  # or "base"
    messages=build_messages(
        schema="CREATE TABLE customers (id INTEGER, name TEXT, city TEXT);",
        question="Which customers live in London?",
    ),
    temperature=0,
    max_tokens=256,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(reply.choices[0].message.content)
```

`enable_thinking: False` matters: the model was fine-tuned without Qwen's thinking mode.

## Settings

| vLLM option | Value here | Why |
|---|---|---|
| `--enable-lora`, `--lora-modules` | `text2sql=<adapter>` | Serves the adapter as its own model name |
| `--max-lora-rank` | 64 | Must be at least the adapter's rank, which is 16 |
| `--dtype` | `half` | 16-bit weights. A T4 has no native bf16 |
| `--max-model-len` | 2048 | Prompts here are short, and a lower limit leaves room for more requests |
| `--gpu-memory-utilization` | 0.85 | Share of GPU memory that vLLM reserves when it starts |

vLLM fills the memory it reserves with KV cache. High memory use in `nvidia-smi` is therefore normal.

**On a shared GPU,** reserve less. The number is a share of the whole GPU or MIG slice:

```bash
GPU_SHARE=0.3 docker compose up
bash scripts/serve.sh adapter --gpu-memory-utilization 0.3
```

## Security

The server has no login, so both setups listen only on your own machine. To use it from another
computer, open an SSH tunnel instead of exposing the port:

```bash
ssh -L 8000:127.0.0.1:8000 USER@SERVER
```

## Common problems

| Problem | Fix |
|---|---|
| `pip install vllm` fails on Windows | Use WSL 2, Docker or Colab |
| Docker says it can't find an NVIDIA driver or device | Install the NVIDIA Container Toolkit and restart Docker |
| Out of memory at startup | Lower the reserved share, or add `--max-model-len 1024` |
| The server fails while loading the adapter | Run `text2sql merge`, then `bash scripts/serve.sh merged` |
| Port 8000 is in use | `PORT=8001 docker compose up`, or `PORT=8001 bash scripts/serve.sh` |

## Status

The server options were checked against the vLLM 0.36.0 source. The setup has not been run on a GPU
yet.
