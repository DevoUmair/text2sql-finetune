"""Download the dataset, keep only examples that really run, and split them."""

import argparse
import json
import re
import sqlite3
from pathlib import Path

from datasets import load_dataset

from text2sql.database import build_database, get_layout, get_schema, run_query

DATASET = "gretelai/synthetic_text_to_sql"
MAX_CHARS = 4000  # keeps every prompt inside the model's context setting
# Results that change between runs can't be scored fairly.
UNSTABLE = re.compile(r"\b(now|current_\w+|random|curdate|getdate)\b", re.IGNORECASE)


def clean(row):
    """Return (example, table layout), or (None, reason) if the row is unusable."""
    sql = row["sql"].strip().rstrip(";").strip()
    if not sql.lower().startswith(("select", "with")):
        return None, "not a SELECT"
    if UNSTABLE.search(sql) or UNSTABLE.search(row["sql_context"]):
        return None, "result changes over time"
    try:
        conn = build_database(row["sql_context"])
    except (sqlite3.Error, sqlite3.Warning, ValueError):
        return None, "tables don't build in SQLite"
    try:
        _, rows = run_query(conn, sql)
        schema = get_schema(conn)
        layout = get_layout(conn)
    except (sqlite3.Error, sqlite3.Warning, ValueError):
        return None, "query fails in SQLite"
    finally:
        conn.close()
    if all(value is None for r in rows for value in r):
        return None, "empty result"
    if len(schema) + len(row["sql_prompt"]) + len(sql) > MAX_CHARS:
        return None, "too long"
    example = {
        "id": row["id"],
        "schema": schema,
        "question": row["sql_prompt"].strip(),
        "sql": sql,
        "setup": row["sql_context"],
        "complexity": row["sql_complexity"],
    }
    return example, layout


def collect(rows, count, used_layouts, dropped):
    """Take `count` clean examples whose table layout is not in `used_layouts`."""
    examples, layouts, questions = [], set(), set()
    for row in rows:
        if len(examples) == count:
            break
        example, layout = clean(row)
        if example is None:
            dropped[layout] = dropped.get(layout, 0) + 1
        elif layout in used_layouts:
            dropped["tables already in another split"] = dropped.get("tables already in another split", 0) + 1
        elif (key := (layout, example["question"].lower())) not in questions:
            questions.add(key)
            layouts.add(layout)
            examples.append(example)
    return examples, layouts


def main(argv=None):
    p = argparse.ArgumentParser(prog="text2sql prepare", description=__doc__)
    p.add_argument("--train", type=int, default=5000)
    p.add_argument("--validation", type=int, default=200)
    p.add_argument("--test", type=int, default=500)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    raw = load_dataset(DATASET)
    source = {name: raw[name].shuffle(seed=args.seed) for name in ("train", "test")}

    # Test is chosen first, so its tables can be kept out of the other splits.
    dropped, used = {}, set()
    splits = {}
    for name, origin in (("test", "test"), ("validation", "train"), ("train", "train")):
        splits[name], layouts = collect(source[origin], getattr(args, name), used, dropped)
        used |= layouts

    args.out.mkdir(parents=True, exist_ok=True)
    for name, examples in splits.items():
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in examples)
        print(f"{name:<11}{len(examples):>6} examples")
        if len(examples) < getattr(args, name):
            print(f"  warning: asked for {getattr(args, name)}, the dataset ran out")
    print("\nSkipped rows:")
    for reason, n in sorted(dropped.items(), key=lambda item: -item[1]):
        print(f"{n:>7}  {reason}")
