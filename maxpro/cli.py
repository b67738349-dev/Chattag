import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path.home() / ".maxpro"
DATA = ROOT / "datasets"
MODELS = ROOT / "models"
RUNS = ROOT / "runs"

def init_dirs():
    for p in (DATA, MODELS, RUNS):
        p.mkdir(parents=True, exist_ok=True)

def status():
    init_dirs()
    print("MAX PRO AI / Termux Engine")
    print("Data:", DATA)
    print("Models:", MODELS)
    print("Runs:", RUNS)
    try:
        import numpy
        print("NumPy:", numpy.__version__)
    except ImportError:
        print("NumPy: not installed")
    try:
        import torch
        print("PyTorch:", torch.__version__)
    except ImportError:
        print("PyTorch: not installed (optional; needed for LoRA fine-tuning)")
    print("Scratch trainer: available")
    print("LoRA trainer: requires compatible PyTorch + Transformers + PEFT")

def train_scratch(args):
    from .scratch import train
    init_dirs()
    train(Path(args.dataset).expanduser(), args.epochs, args.learning_rate,
          RUNS / args.name)

def finetune(args):
    from .lora import run_lora
    init_dirs()
    run_lora(
        model=args.model,
        dataset=Path(args.dataset).expanduser(),
        output=MODELS / args.name,
        epochs=args.epochs,
        rank=args.rank,
        max_length=args.max_length
    )

def main():
    parser = argparse.ArgumentParser(prog="maxpro",
        description="MAX PRO AI local training engine")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Show engine and dependency status")

    p = sub.add_parser("train-scratch", help="Train a small neural network from scratch")
    p.add_argument("--dataset", required=True, help="CSV with text,label columns")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--name", default="scratch-model")
    p.set_defaults(func=train_scratch)

    p = sub.add_parser("finetune", help="LoRA fine-tune a compatible local HF model")
    p.add_argument("--model", required=True, help="Local Hugging Face model directory")
    p.add_argument("--dataset", required=True, help="JSONL file; each line has a text field")
    p.add_argument("--name", default="maxpro-lora")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--max-length", type=int, default=256)
    p.set_defaults(func=finetune)

    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        status()

if __name__ == "__main__":
    main()
