"""Where answers come from: a model loaded in this process, or a vLLM server."""

import threading

from text2sql.config import ADAPTER_NAME, MAX_NEW_TOKENS
from text2sql.prompts import build_messages, render_prompt

BASE_NAME = "base"


class BackendError(Exception):
    """The model could not produce an answer."""


class TransformersBackend:
    """Runs on the CPU or an NVIDIA GPU. One loaded model serves both base and fine-tuned."""

    def __init__(self, model_id, adapter=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
        self.models = [BASE_NAME]
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
            self.models.append(ADAPTER_NAME)
        self.model.eval()
        # Switching the adapter on and off changes the shared model, so take turns.
        self._lock = threading.Lock()

    def generate(self, model, schema, question):
        prompt = render_prompt(self.tokenizer, schema, question)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self._lock:
            if model == BASE_NAME and ADAPTER_NAME in self.models:
                with self.model.disable_adapter():
                    output = self._run(inputs)
            else:
                output = self._run(inputs)
        return self.tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    def _run(self, inputs):
        import torch

        with torch.inference_mode():
            return self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)


class VLLMBackend:
    """Sends requests to the server started by scripts/serve.sh."""

    def __init__(self, url):
        from openai import OpenAI, OpenAIError

        self._error = OpenAIError
        self.client = OpenAI(base_url=url, api_key="not-needed", timeout=60)
        try:
            self.models = [m.id for m in self.client.models.list()]
        except OpenAIError as error:
            raise BackendError(f"No vLLM server at {url} ({error})") from error

    def generate(self, model, schema, question):
        try:
            reply = self.client.chat.completions.create(
                model=model,
                messages=build_messages(schema, question),
                temperature=0,
                max_tokens=MAX_NEW_TOKENS,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except self._error as error:
            raise BackendError(f"The vLLM server failed: {error}") from error
        return reply.choices[0].message.content or ""
