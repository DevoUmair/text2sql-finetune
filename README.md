# Text-to-SQL: fine-tuning a small language model

Ask a question in plain English and get a SQL query that runs. This project fine-tunes
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), a model small enough for a laptop, and checks
the improvement by **running** the SQL it writes, not just reading it.

[Model on Hugging Face](https://huggingface.co/UmairLafir/text2sql-qwen3-0.6b) ·
[Try it in Colab](https://colab.research.google.com/github/DevoUmair/text2sql-finetune/blob/main/notebooks/demo.ipynb)

![The base model leaves out the gender column; the fine-tuned model answers correctly](docs/images/app.png)

*Same question, same database. The base model forgets to show which average belongs to which gender.
The fine-tuned model gets it right.*

## Why this project

Large models write good SQL, but they cost money per request and may need your data to leave your
machine. A small model is cheap and private, but makes more mistakes. This project measures how much
of that gap fine-tuning can close.

## Results

Tested on 114 harder questions: joins, subqueries, window functions and set operations. None of
their tables appear in the training data.

| Model | Correct results | 95% range | Valid SQL |
|---|---|---|---|
| Qwen3-0.6B | 17.5% (20) | 11.7–25.6% | 71.1% |
| **Fine-tuned on 300 examples** | **26.3% (30)** | 19.1–35.1% | 71.1% |

| Question type | Questions | Base | Fine-tuned |
|---|---|---|---|
| Single join | 67 | 20.9% | **37.3%** |
| Window functions | 20 | 5.0% | 5.0% |
| Subqueries | 16 | 25.0% | 12.5% |
| Multiple joins | 8 | 12.5% | 12.5% |
| Set operations | 3 | 0.0% | 33.3% |

**What improved:** the model returns the requested columns more often (29 → 20 mistakes) and makes
fewer ambiguous joins (10 → 5).

**What didn't:** it still invents columns that don't exist (20 → 25 mistakes).

**How sure is this?** Fine-tuning fixed 17 questions and broke 7. That is promising but not
conclusive (exact McNemar test, p = 0.064). This was a first run on 300 of the 5,000 prepared
examples; training on all of them is the next step. Scores and every failed query are in
[evals/](evals/).

## How it works

```mermaid
flowchart LR
    A[Public dataset] --> B[Clean and split]
    B --> C[LoRA fine-tuning]
    C --> D[Run generated SQL and score it]
    D --> E[REST API and web page]
```

**Data.** The source is
[gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)
(Apache 2.0). An example is kept only if its tables build in SQLite and its query returns real
values. No two splits share the same set of tables, so the test uses schemas the model has not seen.

**Training.** LoRA trains about 10 million extra weights (1.7% of the total) and leaves the original
model unchanged. The run above took 24 minutes on a laptop CPU. On an NVIDIA GPU, training uses
4-bit QLoRA.

**Evaluation.** Each generated query runs against the example's own database, and its rows are
compared with the reference. Row order counts only when the reference has `ORDER BY`. Failed
examples are saved to `evals/<name>_failures.jsonl` for error analysis.

**Safety.** Generated SQL can only read. Writes and `ATTACH` are blocked, and slow queries are
stopped after two seconds.

## Project structure

```
├── src/text2sql/
│   ├── cli.py          the text2sql command
│   ├── config.py       default model, paths and limits
│   ├── prompts.py      one prompt format for training, evaluation and the app
│   ├── database.py     read-only SQL execution and scoring
│   ├── prepare.py      download, clean and split the data
│   ├── train.py        LoRA fine-tuning (4-bit QLoRA on an NVIDIA GPU)
│   ├── evaluate.py     generate SQL, run it and score it
│   ├── benchmark.py    measure speed with Transformers or vLLM
│   ├── merge.py        merge the adapter into the base model
│   ├── backends.py     run the model locally or through vLLM
│   ├── api.py          REST API
│   ├── ui.py           test page
│   └── app.py          starts the API and the page
├── scripts/            GPU server setup and vLLM server
├── notebooks/          Colab: quick demo, full run with vLLM, speed benchmark
├── docs/               GPU server guide, model card, screenshots
├── evals/              saved scores and failed examples
├── tests/
├── compose.yaml        optional vLLM server in Docker
└── pyproject.toml      dependencies and tool settings
```

`data/` and `outputs/` are created when you run the project and are not committed.

## Quick start: fine-tune on your own computer

You need Python 3.11+. Without an NVIDIA GPU, training runs on the CPU and is slow, so these
commands use part of the data.

```powershell
git clone https://github.com/DevoUmair/text2sql-finetune
cd text2sql-finetune
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[train,app,dev]"

text2sql prepare
text2sql evaluate --name base-hard --hard
text2sql train --limit 300 --validation-limit 20 --batch-size 1
text2sql evaluate --name finetuned-hard --hard --adapter outputs/adapter
```

On Linux or macOS, activate with `source .venv/bin/activate`. If training stops, repeat the
command with `--resume`. Run `text2sql <command> --help` to see every option.

## Test the model: API and web page

```powershell
text2sql app
```

To skip training and use the published model, first run
`hf download UmairLafir/text2sql-qwen3-0.6b --local-dir outputs/adapter`.

- **Page:** http://127.0.0.1:7860 shows the base and fine-tuned models side by side. Type your own
  tables and question, or load a test example to see whether each answer is correct.
- **API docs:** http://127.0.0.1:7860/docs

![Interactive API documentation](docs/images/api.png)

```bash
curl http://127.0.0.1:7860/api/query -H "Content-Type: application/json" \
  -d '{"question": "Which customers live in London?"}'
```

The reply contains the SQL, the rows and the time taken. Send `database` to use your own tables,
`expected_sql` to have the answer graded, and `model` to choose `base` or `text2sql`.

The model runs inside the app. To use a vLLM server instead, add
`--vllm-url http://127.0.0.1:8000/v1`. The app has no login, so keep it on your own machine.

## Serve with vLLM (optional, NVIDIA GPU)

The app runs without vLLM. If you have an NVIDIA GPU, vLLM can answer many requests at the same time
by batching them. One server hosts both models: the LoRA adapter is loaded on top of the base model,
so the base weights are in memory only once.

```mermaid
flowchart LR
    U[Web page or REST API] --> V[vLLM server]
    V --> B[base: Qwen3-0.6B]
    V --> F[text2sql: Qwen3-0.6B + LoRA adapter]
```

**With Docker.** You need Docker with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
The vLLM image is a download of about 12 GB.

```bash
pip install -e ".[app]" huggingface_hub
hf download UmairLafir/text2sql-qwen3-0.6b --local-dir outputs/adapter

docker compose up                                      # keep this running
text2sql app --vllm-url http://127.0.0.1:8000/v1       # in a second terminal
```

By default vLLM reserves 85% of the GPU memory. On a shared GPU, use a smaller share:
`GPU_SHARE=0.3 docker compose up`.

**Without Docker, on Linux.** Follow [docs/gpu-server.md](docs/gpu-server.md), which also covers
training and scoring on the GPU.

**No GPU?** Run `notebooks/colab.ipynb` on a Colab GPU. It trains, scores and serves with vLLM.

The server speaks the OpenAI API, so other tools can use it too:

```bash
curl http://127.0.0.1:8000/v1/models
```

### Measure the speed

```bash
text2sql benchmark --name transformers --engine hf --requests 30    # needs the [train] install
text2sql benchmark --name vllm --concurrency 1 8 32 64              # needs the vLLM server
```

Stop one before you start the other, so they don't share the GPU. The benchmark reports requests and
tokens per second, the time to the first token and the full response time, both as the median (p50)
and the slowest 5% (p95). Each load level gets new questions, because vLLM caches prompts and repeats
would look too fast. Results are saved in `evals/benchmarks/`.

[Run it on a Colab GPU](https://colab.research.google.com/github/DevoUmair/text2sql-finetune/blob/main/notebooks/benchmark.ipynb).
No results are published yet.

`text2sql evaluate` uses vLLM when it is installed and Transformers otherwise. Compare only runs
that used the same engine, `--limit` and `--hard` setting.

## Limits

- The test data is synthetic and its databases are small, so a wrong query can sometimes return the
  right rows by chance. Scores will be lower on large real-world databases.
- Some reference answers in the dataset are wrong. For example, one question asks for the station
  with the lowest fares, but its reference query lists every station.
- The model sees table definitions, not rows, so it can't know that a table stores `'USA'` instead of
  `'United States'`.
- vLLM serving and 4-bit GPU training are included but have not been run yet.

## Development

```bash
pytest
ruff check src tests
ruff format src tests
```

## Credits

This started from [Thirumurugan's GPT-OSS fine-tuning tutorial](https://github.com/Thirumurugan240/Fine_Tune_GPT_OSS_Model)
and was rewritten with a new task, dataset, evaluation and app.
