"""Web page for testing the model by hand."""

import random

import gradio as gr
from pydantic import ValidationError

from text2sql.api import SHOP, QueryRequest, RequestError, answer
from text2sql.backends import BackendError

TITLES = {"base": "Base model", "text2sql": "Fine-tuned model"}
VERDICTS = {"correct": "✅ Correct", "wrong_result": "❌ Wrong result", "invalid_sql": "❌ Invalid SQL"}


def ask(backend, model, question, database, expected_sql):
    """Return (sql, table, status message)."""
    try:
        request = QueryRequest(
            question=question.strip(),
            database=database,
            model=model,
            expected_sql=(expected_sql or "").strip() or None,
        )
        result = answer(backend, request)
    except ValidationError as error:
        problem = error.errors()[0]
        return "", None, f"Check the {problem['loc'][0]} field: {problem['msg']}"
    except (RequestError, BackendError) as error:
        return "", None, str(error)

    parts = [VERDICTS[result.verdict]] if result.verdict else []
    parts.append(f"Query failed: {result.error}" if result.error else f"{len(result.rows)} row(s)")
    parts.append(f"{result.seconds} s")
    table = None if result.error else {"headers": result.columns, "data": result.rows}
    return result.sql, table, " · ".join(parts)


def build_ui(backend, examples):
    with gr.Blocks(title="Text to SQL") as page:
        gr.Markdown("# Text to SQL\nAsk a question about the database below. Queries run read-only.")
        with gr.Row():
            with gr.Column():
                question = gr.Textbox(label="Question", value="Which customers live in London?", lines=2)
                expected = gr.Textbox(label="Correct SQL (optional, used to grade the answer)", lines=2)
                with gr.Row():
                    run = gr.Button("Run", variant="primary")
                    load = gr.Button("Load a test example", interactive=bool(examples))
            database = gr.Code(
                label="Database (CREATE and INSERT)", value=SHOP, language="sql", lines=8, wrap_lines=True
            )
        with gr.Row():
            for model in backend.models:
                with gr.Column():
                    gr.Markdown(f"### {TITLES.get(model, model)}")
                    outputs = [
                        gr.Textbox(label="SQL", lines=4, interactive=False),
                        gr.Dataframe(label="Result"),
                        gr.Markdown(),
                    ]
                run.click(
                    lambda q, d, e, m=model: ask(backend, m, q, d, e),
                    [question, database, expected],
                    outputs,
                    api_name=f"ask_{model}",
                )

        def pick():
            example = random.choice(examples)
            return example["question"], example["setup"], example["sql"]

        load.click(pick, None, [question, database, expected], api_name="example")
    return page
