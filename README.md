# MAX PRO AI — Termux Training Engine

## Two training paths

1. `train-scratch`: trains a small bag-of-words MLP classifier from scratch using NumPy.
   This is a real neural-network training example, but it is **not** a generative LLM.
2. `finetune`: performs LoRA fine-tuning of a local Hugging Face causal language model.
   It requires PyTorch, Transformers, Datasets and PEFT. On Android, this dependency
   stack may not install or run; a Debian proot environment is the more plausible
   route, but compatibility and available RAM must be checked first.

## Install in Termux

```bash
pkg update && pkg upgrade
pkg install python git
python -m pip install --upgrade pip
git clone YOUR_PROJECT_REPOSITORY
cd MAX_PRO_AI_Termux
python -m pip install -e .
maxpro status
```

If you already have the ZIP, extract it and `cd` into the extracted folder instead
of using the `git clone` line.

## Test scratch training

```bash
maxpro train-scratch --dataset examples/classification.csv --epochs 50
```

The trained weights and metadata are saved under `~/.maxpro/runs/scratch-model/`.

## LoRA fine-tuning

Prepare a **small, compatible local** Hugging Face model directory and a JSONL
file where each line contains a `text` field. Then run:

```bash
maxpro finetune --model /absolute/path/to/local-model \
  --dataset examples/instructions.jsonl --name my-adapter --epochs 1
```

The command deliberately uses `local_files_only=True`: it does not silently
download a large model. The LoRA adapter is saved under `~/.maxpro/models/`.

Install optional dependencies only in a compatible environment:

```bash
python -m pip install torch transformers datasets peft accelerate
```

This may fail on native Termux because PyTorch wheels/native dependencies are
not universally available for Android. Do not assume the command will work.
A Debian proot distribution may help, but it does not make the phone's RAM or
CPU more powerful.

## CLI

- `maxpro status`
- `maxpro train-scratch --dataset ...`
- `maxpro finetune --model ... --dataset ...`

## Important limitations

- A 200,000-token context is not created by this training CLI. It requires a model
  trained for that context length, a runtime that supports it, and enough memory.
- Training a useful LLM from scratch is far beyond the practical compute and
  storage budget of a Poco C85. The scratch trainer is a small classifier for
  testing the training pipeline.
- The LoRA path is real code, but its success depends on the model architecture,
  target module names, library versions, CPU/RAM and Android environment.
- Keep training datasets small, lawful, and free of private information.
