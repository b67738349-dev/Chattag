"""Optional LoRA fine-tuning. Requires a compatible PyTorch/Transformers stack."""
def run_lora(model, dataset, output, epochs, rank, max_length):
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    try:
        import torch
        from datasets import load_dataset
        from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
        from peft import LoraConfig, get_peft_model, TaskType
    except ImportError as exc:
        raise RuntimeError(
            "LoRA training dependencies are missing. Install a compatible "
            "PyTorch, transformers, datasets and peft environment first. "
            "On Android this is generally more practical inside Debian via proot; "
            "PyTorch installation may still be unsupported on the device."
        ) from exc

    print("Loading local model:", model)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model, local_files_only=True, torch_dtype=torch.float32
    )
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank, lora_alpha=rank * 2, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"]
    )
    tuned = get_peft_model(base, config)
    raw = load_dataset("json", data_files=str(dataset), split="train")
    if "text" not in raw.column_names:
        raise ValueError("JSONL dataset must have a 'text' field on every row.")

    def tokenize_batch(batch):
        tokens = tokenizer(batch["text"], truncation=True,
                           max_length=max_length, padding="max_length")
        tokens["labels"] = [x.copy() for x in tokens["input_ids"]]
        return tokens

    tokenized = raw.map(tokenize_batch, batched=True, remove_columns=raw.column_names)
    output.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=1,
        save_strategy="epoch",
        report_to="none",
        use_cpu=not torch.cuda.is_available()
    )
    trainer = Trainer(model=tuned, args=training_args, train_dataset=tokenized)
    trainer.train()
    tuned.save_pretrained(output)
    tokenizer.save_pretrained(output)
    print("LoRA adapter saved to", output)
