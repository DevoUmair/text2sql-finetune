"""Start the REST API and the test page.

text2sql app                                         load the model in this process
text2sql app --vllm-url http://127.0.0.1:8000/v1     use a running vLLM server
"""

import argparse
import json
import sys
from pathlib import Path

from text2sql.backends import BackendError, TransformersBackend, VLLMBackend
from text2sql.config import ADAPTER_DIR, BASE_MODEL
from text2sql.prompts import read_jsonl


def load_backend(args):
    if args.vllm_url:
        return VLLMBackend(args.vllm_url)
    config = Path(args.adapter) / "adapter_config.json"
    if not config.exists():
        print(f"No adapter in {args.adapter}: showing only the base model.")
        return TransformersBackend(args.model or BASE_MODEL)
    trained_on = json.loads(config.read_text(encoding="utf-8"))["base_model_name_or_path"]
    return TransformersBackend(args.model or trained_on, args.adapter)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="text2sql app", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", help="default: the model the adapter was trained on")
    p.add_argument("--adapter", default=ADAPTER_DIR)
    p.add_argument("--vllm-url", help="use this vLLM server instead of loading a model")
    p.add_argument("--data", type=Path, default=Path("data"), help="folder with test.jsonl")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="temporary public link to the page, without the API")
    args = p.parse_args(argv)

    import gradio as gr
    import uvicorn

    from text2sql.api import create_api
    from text2sql.ui import build_ui

    try:
        backend = load_backend(args)
    except BackendError as error:
        sys.exit(str(error))
    test_file = args.data / "test.jsonl"
    page = build_ui(backend, read_jsonl(test_file) if test_file.exists() else [])
    if args.share:
        page.launch(share=True, server_name=args.host, server_port=args.port)
        return
    app = gr.mount_gradio_app(
        create_api(backend), page, path="/", server_name=args.host, server_port=args.port
    )
    print(f"Page: http://{args.host}:{args.port}   API docs: http://{args.host}:{args.port}/docs")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
