"""One prompt format, shared by training, evaluation and the app."""

import json
import re

SYSTEM = "You translate questions into SQLite queries. Reply with one SELECT query and nothing else."


def build_messages(schema, question, examples=()):
    messages = [{"role": "system", "content": SYSTEM}]
    for ex in examples:
        messages.append({"role": "user", "content": _user(ex["schema"], ex["question"])})
        messages.append({"role": "assistant", "content": ex["sql"]})
    messages.append({"role": "user", "content": _user(schema, question)})
    return messages


def _user(schema, question):
    return f"Schema:\n{schema}\n\nQuestion: {question}"


def render_prompt(tokenizer, schema, question, examples=()):
    return tokenizer.apply_chat_template(
        build_messages(schema, question, examples),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def extract_sql(text):
    """Pull the query out of a reply that may contain thinking or a code fence."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    fence = re.search(r"```(?:\w+)?\s*\n(.*?)```", text, flags=re.DOTALL)
    return (fence.group(1) if fence else text).strip().rstrip(";").strip()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
