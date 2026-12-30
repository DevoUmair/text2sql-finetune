---
base_model: Qwen/Qwen3-0.6B
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
language: en
datasets:
  - gretelai/synthetic_text_to_sql
tags:
  - text-to-sql
  - sql
  - sqlite
  - lora
  - trl
widget:
  - text: Customers in London
    messages:
      - role: system
        content: You translate questions into SQLite queries. Reply with one SELECT query and nothing else.
      - role: user
        content: |-
          Schema:
          CREATE TABLE customers (id INTEGER, name TEXT, city TEXT);

          Question: Which customers live in London?
---

# Text-to-SQL Qwen3-0.6B (LoRA)

A LoRA adapter that improves [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) at turning English
questions into SQLite queries.

- **Code and documentation:** [github.com/DevoUmair/text2sql-finetune](https://github.com/DevoUmair/text2sql-finetune)
- **Try it in your browser:** [Colab demo](https://colab.research.google.com/github/DevoUmair/text2sql-finetune/blob/main/notebooks/demo.ipynb)
- **Serve it with vLLM:** [guide](https://github.com/DevoUmair/text2sql-finetune/blob/main/docs/vllm.md)

**This is an early version**, trained on only 300 examples.

## Results

Each generated query was run, and its rows were compared with the reference. The test has 114 harder
questions (joins, subqueries, window functions, set operations) on tables not used in training.

| Model | Correct results | 95% range | Valid SQL |
|---|---|---|---|
| Qwen3-0.6B | 17.5% | 11.7–25.6% | 71.1% |
| **This adapter** | **26.3%** | 19.1–35.1% | 71.1% |

The adapter fixed 17 questions and broke 7. With this few questions the gain is not yet
statistically conclusive (exact McNemar test, p = 0.064).

## Use it

The model expects this prompt format. It must see your `CREATE TABLE` statements.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(base)
model = PeftModel.from_pretrained(
    AutoModelForCausalLM.from_pretrained(base), "UmairLafir/text2sql-qwen3-0.6b"
)

schema = "CREATE TABLE customers (id INTEGER, name TEXT, city TEXT);"
question = "Which customers live in London?"
messages = [
    {
        "role": "system",
        "content": "You translate questions into SQLite queries. "
        "Reply with one SELECT query and nothing else.",
    },
    {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion: {question}"},
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = tokenizer(prompt, return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Training

| | |
|---|---|
| Data | 300 cleaned examples from [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) |
| Method | LoRA, rank 16, alpha 32, dropout 0.05, all linear layers |
| Settings | 1 epoch, 75 steps, learning rate 2e-4, effective batch size 4 |
| Hardware | Laptop CPU, 24 minutes |
| Validation loss | 0.32 |

## Limits

- It still often invents columns or joins tables wrongly. Check every query before you rely on it.
- Run its SQL only with read-only access.
- It was trained and tested on synthetic English questions, small databases and SQLite only.
- Some reference answers in the dataset are wrong, which affects both training and scores.
