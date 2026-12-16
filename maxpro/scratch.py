"""A small, real bag-of-words MLP classifier trained from CSV text,label."""
import csv
import json
import re
from pathlib import Path
import numpy as np

def tokenize(text):
    return re.findall(r"[a-zа-яё0-9]+", str(text).lower())

def train(csv_path, epochs, learning_rate, output_dir):
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    rows = []
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"text", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain columns named text,label")
        rows = [(r["text"], r["label"]) for r in reader if r["text"] and r["label"]]
    if len(rows) < 4:
        raise ValueError("Need at least 4 labeled examples.")

    vocab = {}
    labels = sorted({label for _, label in rows})
    label_to_id = {v:i for i,v in enumerate(labels)}
    for text, _ in rows:
        for word in tokenize(text):
            if word not in vocab:
                vocab[word] = len(vocab)
    if not vocab or len(labels) < 2:
        raise ValueError("Dataset needs words and at least 2 different labels.")

    x = np.zeros((len(rows), len(vocab)), dtype=np.float32)
    y = np.zeros(len(rows), dtype=np.int64)
    for i, (text, label) in enumerate(rows):
        for word in tokenize(text):
            x[i, vocab[word]] += 1.0
        y[i] = label_to_id[label]
    x /= np.maximum(x.sum(axis=1, keepdims=True), 1.0)

    rng = np.random.default_rng(42)
    w1 = rng.normal(0, 0.1, (len(vocab), 32)).astype(np.float32)
    b1 = np.zeros((1, 32), dtype=np.float32)
    w2 = rng.normal(0, 0.1, (32, len(labels))).astype(np.float32)
    b2 = np.zeros((1, len(labels)), dtype=np.float32)
    targets = np.eye(len(labels), dtype=np.float32)[y]

    for epoch in range(epochs):
        h_pre = x @ w1 + b1
        h = np.maximum(h_pre, 0)
        logits = h @ w2 + b2
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        loss = -np.log(np.maximum(probs[np.arange(len(y)), y], 1e-9)).mean()

        grad = (probs - targets) / len(y)
        gw2 = h.T @ grad
        gb2 = grad.sum(axis=0, keepdims=True)
        gh = grad @ w2.T
        gh[h_pre <= 0] = 0
        gw1 = x.T @ gh
        gb1 = gh.sum(axis=0, keepdims=True)

        w1 -= learning_rate * gw1
        b1 -= learning_rate * gb1
        w2 -= learning_rate * gw2
        b2 -= learning_rate * gb2

        if (epoch + 1) % max(1, epochs // 10) == 0:
            print(f"epoch {epoch+1}/{epochs} loss={loss:.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / "weights.npz", w1=w1, b1=b1, w2=w2, b2=b2)
    (output_dir / "metadata.json").write_text(json.dumps({
        "kind":"bag-of-words-mlp-classifier",
        "vocabulary":vocab, "labels":labels,
        "warning":"Toy classifier; not a generative language model."
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved trained classifier to", output_dir)
