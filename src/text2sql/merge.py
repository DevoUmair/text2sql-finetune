"""Merge the adapter into the base model, giving one plain model folder for vLLM."""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from text2sql.config import ADAPTER_DIR, BASE_MODEL, MERGED_DIR


def main(argv=None):
    p = argparse.ArgumentParser(prog="text2sql merge", description=__doc__)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--adapter", default=ADAPTER_DIR)
    p.add_argument("--out", default=MERGED_DIR)
    args = p.parse_args(argv)

    device = {"": 0} if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map=device)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.out)
    print("Merged model saved to", args.out)
