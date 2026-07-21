"""
Step 2: your first real neural network.

Task: read a car problem description and predict its urgency (low / medium /
high) - e.g. "brakes are grinding" should come out "high", "wiper motor is
dead" should come out "low". This is a classic *classification* problem, and
it uses every core piece you need before tackling a transformer:

  - turning text into numbers (here: a simple "bag of words" - a vector
    counting which words appear, ignoring order)
  - a feedforward neural network (`nn.Module` with `nn.Linear` layers)
  - a loss function for classification (cross-entropy)
  - an optimizer that uses those loss gradients to update the weights (Adam)
  - a training loop with a train/validation split, so we can tell whether the
    network is actually learning general patterns rather than memorizing

Run `python data/text/generate_dataset.py` first if car_dataset.jsonl doesn't exist yet.
"""

import json
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

random.seed(0)
torch.manual_seed(0)

DATA_PATH = Path(__file__).parent.parent / "data" / "text" / "car_dataset.jsonl"
URGENCY_LABELS = ["low", "medium", "high"]


def load_records():
    records = []
    with DATA_PATH.open(encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def tokenize(text: str):
    # Very simple tokenizer: lowercase, split on whitespace, strip punctuation.
    return [w.strip(".,!?").lower() for w in text.split() if w.strip(".,!?")]


def build_vocab(records, max_size=800):
    counts = Counter()
    for r in records:
        counts.update(tokenize(r["problem_description"]))
    most_common = [w for w, _ in counts.most_common(max_size)]
    # index 0 is reserved for "unknown word" so the vocab always has a fallback.
    word_to_idx = {"<unk>": 0}
    for w in most_common:
        word_to_idx[w] = len(word_to_idx)
    return word_to_idx


def bag_of_words(text: str, word_to_idx: dict) -> torch.Tensor:
    vec = torch.zeros(len(word_to_idx))
    for w in tokenize(text):
        idx = word_to_idx.get(w, 0)
        vec[idx] += 1.0
    return vec


class UrgencyClassifier(nn.Module):
    """A small feedforward network: input -> hidden -> hidden -> 3 classes."""

    def __init__(self, vocab_size: int, hidden_size: int = 64, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vocab_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),  # raw scores ("logits"), one per class
        )

    def forward(self, x):
        return self.net(x)


def main():
    records = load_records()
    random.shuffle(records)

    word_to_idx = build_vocab(records)
    print(f"Vocabulary size: {len(word_to_idx)} words")

    # Turn every record into (bag-of-words vector, urgency label index).
    X = torch.stack([bag_of_words(r["problem_description"], word_to_idx) for r in records])
    y = torch.tensor([URGENCY_LABELS.index(r["urgency"]) for r in records])

    # Train/validation split: hold out 15% of the data to check generalization.
    n_val = int(0.15 * len(records))
    X_train, y_train = X[n_val:], y[n_val:]
    X_val, y_val = X[:n_val], y[:n_val]
    print(f"Train examples: {len(X_train)} | Validation examples: {len(X_val)}")

    model = UrgencyClassifier(vocab_size=len(word_to_idx))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    batch_size = 64
    epochs = 15
    n_train = len(X_train)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        total_loss = 0.0

        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = X_train[idx], y_train[idx]

            logits = model(xb)             # forward pass: raw class scores
            loss = loss_fn(logits, yb)     # how wrong those scores are

            optimizer.zero_grad()          # reset gradients from last step
            loss.backward()                # compute new gradients
            optimizer.step()               # update weights using those gradients

            total_loss += loss.item() * len(idx)

        train_loss = total_loss / n_train

        # Validation: no gradient tracking needed, we're just checking performance.
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_preds = val_logits.argmax(dim=1)
            val_acc = (val_preds == y_val).float().mean().item()

        print(f"epoch {epoch + 1:2d}/{epochs} | train_loss={train_loss:.4f} | val_accuracy={val_acc:.3f}")

    # Try it on a few made-up examples to see the network reason about new text.
    print("\n=== Trying the trained classifier on new, unseen sentences ===")
    examples = [
        "brakes are grinding loudly every time I stop",
        "one of my tail lights burned out",
        "engine is overheating and steam is coming from the hood",
        "check engine light is on but everything drives normally",
    ]
    model.eval()
    with torch.no_grad():
        for text in examples:
            vec = bag_of_words(text, word_to_idx).unsqueeze(0)
            probs = torch.softmax(model(vec), dim=1).squeeze(0)
            pred = URGENCY_LABELS[probs.argmax().item()]
            print(f"  \"{text}\"\n    -> predicted urgency: {pred}  (probs: "
                  f"low={probs[0]:.2f}, medium={probs[1]:.2f}, high={probs[2]:.2f})")


if __name__ == "__main__":
    main()
