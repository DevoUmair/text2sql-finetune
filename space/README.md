---
title: Text to SQL
emoji: 🗃️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: apache-2.0
models:
  - Qwen/Qwen3-0.6B
  - YOUR_HF_NAME/text2sql-qwen3-0.6b
---

Compares Qwen3-0.6B before and after fine-tuning for text-to-SQL. Generated queries run read-only on
the small database shown on the page.

Code and results: https://github.com/YOUR_GITHUB_NAME/text2sql-finetune
