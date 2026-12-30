"""Command line entry point: text2sql <command> [options]."""

import importlib
import sys

COMMANDS = {
    "prepare": "Download, clean and split the dataset",
    "train": "Fine-tune the base model and save a LoRA adapter",
    "evaluate": "Generate SQL, run it and count correct results",
    "benchmark": "Measure speed, with vLLM or Transformers",
    "merge": "Merge the adapter into the base model",
    "app": "Start the REST API and the test page",
}


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else "--help"
    if command not in COMMANDS:
        print("Usage: text2sql <command> [options]\n\nCommands:")
        for name, text in COMMANDS.items():
            print(f"  {name:<11}{text}")
        print("\nSee the options of a command with: text2sql <command> --help")
        sys.exit(0 if command in ("-h", "--help") else 2)
    # Imported on demand: each command needs different optional packages.
    try:
        module = importlib.import_module(f"text2sql.{command}")
    except ModuleNotFoundError as error:
        sys.exit(f"Missing package '{error.name}'. See the install steps in README.md.")
    module.main(sys.argv[2:])
