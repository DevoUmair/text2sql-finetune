"""Hugging Face Space: the test page with the published adapter."""

import os
from pathlib import Path

from text2sql.backends import TransformersBackend
from text2sql.config import BASE_MODEL
from text2sql.prompts import read_jsonl
from text2sql.ui import build_ui

ADAPTER = os.environ.get("ADAPTER", "YOUR_HF_NAME/text2sql-qwen3-0.6b")
EXAMPLES = Path(__file__).parent / "examples.jsonl"

build_ui(TransformersBackend(BASE_MODEL, ADAPTER), read_jsonl(EXAMPLES)).launch()
