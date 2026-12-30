# Speed benchmark

`text2sql benchmark` measures how fast the model answers, with plain Transformers or with a vLLM
server. It measures speed only. For correctness, use `text2sql evaluate`.

## Results

None published yet. They will be added here after a run on a GPU.

## Run it

**On Colab:** open
[benchmark.ipynb](https://colab.research.google.com/github/DevoUmair/text2sql-finetune/blob/main/notebooks/benchmark.ipynb),
choose a GPU runtime and select **Run all**.

**On your own GPU:** prepare the questions once, then measure one engine at a time, so they don't
share the GPU.

```bash
text2sql prepare

# Transformers. Needs: pip install -e ".[train,app]"
text2sql benchmark --name transformers --engine hf --requests 30

# vLLM. Start the server first: see vllm.md
text2sql benchmark --name vllm --concurrency 1 8 32 64
```

Each run is saved in `evals/benchmarks/<name>.json`, and the table shows all saved runs together.

| Option | Default | Meaning |
|---|---|---|
| `--concurrency` | 1 8 32 64 | Numbers of simulated users to test (vLLM only) |
| `--requests` | 128 | Requests for each number of users |
| `--model` | `text2sql` | `text2sql` or `base` |
| `--url` | `http://127.0.0.1:8000/v1` | Address of the vLLM server |

## What the numbers mean

| Column | Meaning |
|---|---|
| users | Requests in progress at the same time |
| failed | Requests with no answer. The timings leave them out |
| req/s, tok/s | Finished requests and generated tokens per second: how much the server can handle |
| first token | How long a user waits before text appears |
| response | How long the full answer takes |
| p50 / p95 | The middle value, and the value that 95% of requests stay within |

More users usually means more requests per second but a longer wait for each one. A good operating
point is the highest load at which p95 is still acceptable.

## How it measures

- **Real questions:** prompts come from the test and validation sets, and answers stop when the
  query is complete.
- **Steady load:** each simulated user sends the next request as soon as the last one is answered.
- **No repeats:** each load level gets new questions. vLLM caches prompts, so repeats would look too
  fast.
- **Warm-up:** four requests run first and are not counted.

## Compare fairly

- Transformers handles one request at a time here. Compare it with vLLM at **1 user** to see the
  engine difference, and at more users to see the effect of batching.
- Transformers could also batch requests by hand, which this benchmark doesn't measure.
- Use the same GPU for both, and stop other programs that use it.
- The load generator runs on the same machine as the server, so network time is not included.
- With only 128 requests, p95 depends on about six of them. Use more requests for a firmer number.
