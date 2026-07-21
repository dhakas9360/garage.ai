"""
Turn vehicle-problem text into numbers a transformer can train on.

A neural network only understands numbers, so before any transformer can
read "Problem: brakes are grinding" we need to:
  1. Split text into small pieces called *tokens* (here: whole words and
     punctuation marks - this is a "word-level tokenizer").
  2. Build a *vocabulary*: a fixed list of every token we've seen, each given
     a unique integer id.
  3. *Encode* text into a sequence of those integer ids, and be able to
     *decode* ids back into readable text.
  4. Lay the whole dataset out as one long stream of ids, and build a
     PyTorch `Dataset` that hands out fixed-length chunks of that stream for
     "predict the next token" training - the same setup GPT-style models use.

We build the vocabulary and encode/decode by hand (no external tokenizer
library) so exactly how text becomes numbers stays visible.
"""

import json
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset

DATA_DIR = Path(__file__).parent.parent / "data" / "text"
DATASET_PATH = DATA_DIR / "car_dataset.jsonl"
VOCAB_PATH = DATA_DIR / "vocab.json"
TRAIN_IDS_PATH = DATA_DIR / "train_ids.pt"
VAL_IDS_PATH = DATA_DIR / "val_ids.pt"

END_TOKEN = "<|end|>"
UNK_TOKEN = "<unk>"

# Matches a run of "word" characters (letters/digits/underscore) OR a single
# punctuation character, e.g. "grinding." -> ["grinding", "."].
_WORD_OR_PUNCT = re.compile(r"\w+|[^\w\s]")


def tokenize_words(text: str):
    return _WORD_OR_PUNCT.findall(text)


LABELS = ["Car:", "Problem:", "Diagnosis:", "Actions:", "Urgency:"]


def record_to_tokens(record: dict):
    """Turn one dataset record into the flat list of tokens the model trains on."""
    tokens = []

    tokens.append("Car:")
    tokens.extend(tokenize_words(f"{record['car_year']} {record['car_make']} {record['car_model']}"))
    tokens.append("\n")

    tokens.append("Problem:")
    tokens.extend(tokenize_words(record["problem_description"]))
    tokens.append("\n")

    tokens.append("Diagnosis:")
    tokens.extend(tokenize_words(record["diagnosis"]))
    tokens.append("\n")

    tokens.append("Actions:")
    tokens.extend(tokenize_words(record["recommended_actions"]))
    tokens.append("\n")

    tokens.append("Urgency:")
    tokens.extend(tokenize_words(record["urgency"]))
    tokens.append("\n")

    tokens.append(END_TOKEN)
    return tokens


def prompt_to_tokens(prompt: str):
    """Tokenize an arbitrary prompt string (e.g. for generation) the same way
    record_to_tokens does: labels like 'Diagnosis:' stay as one atomic token,
    everything else is split with tokenize_words, lines are joined with '\\n'
    tokens. No trailing newline is added, so generation continues right after
    the last line (e.g. right after 'Diagnosis:')."""
    lines = prompt.split("\n")
    tokens = []
    for i, line in enumerate(lines):
        line = line.strip()
        matched_label = next((label for label in LABELS if line.startswith(label)), None)
        if matched_label:
            tokens.append(matched_label)
            rest = line[len(matched_label):].strip()
            if rest:
                tokens.extend(tokenize_words(rest))
        elif line:
            tokens.extend(tokenize_words(line))
        if i < len(lines) - 1:
            tokens.append("\n")
    return tokens


# Punctuation tokens get glued to the token before them when decoding, so we
# don't print things like "brakes . " with a spurious space before the period.
_NO_SPACE_BEFORE = set(list(".,!?:;)]}'\"") )


class Vocab:
    """Maps tokens <-> integer ids, and can save/load itself as JSON."""

    def __init__(self, token_to_id: dict):
        self.token_to_id = token_to_id
        self.id_to_token = {i: t for t, i in token_to_id.items()}

    @classmethod
    def build(cls, token_stream, min_freq: int = 1):
        from collections import Counter
        counts = Counter(token_stream)
        token_to_id = {UNK_TOKEN: 0}
        for token, freq in counts.most_common():
            if freq >= min_freq and token not in token_to_id:
                token_to_id[token] = len(token_to_id)
        return cls(token_to_id)

    def __len__(self):
        return len(self.token_to_id)

    def encode(self, tokens):
        unk = self.token_to_id[UNK_TOKEN]
        return [self.token_to_id.get(t, unk) for t in tokens]

    def decode(self, ids):
        tokens = [self.id_to_token.get(i, UNK_TOKEN) for i in ids]
        return detokenize(tokens)

    def save(self, path: Path):
        path.write_text(json.dumps(self.token_to_id, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path):
        token_to_id = json.loads(path.read_text(encoding="utf-8"))
        return cls(token_to_id)


def detokenize(tokens):
    """Best-effort reconstruction of readable text from a token list."""
    out = []
    for tok in tokens:
        if tok == END_TOKEN:
            break
        if tok == "\n":
            out.append("\n")
            continue
        if out and out[-1] not in ("\n",) and tok and tok[0] in _NO_SPACE_BEFORE:
            out.append(tok)
        elif out and out[-1] == "\n":
            out.append(tok)
        else:
            if out:
                out.append(" ")
            out.append(tok)
    return "".join(out)


class LMDataset(Dataset):
    """Yields (input_block, target_block) pairs for next-token-prediction training."""

    def __init__(self, ids: torch.Tensor, block_size: int):
        self.ids = ids
        self.block_size = block_size

    def __len__(self):
        return len(self.ids) - self.block_size

    def __getitem__(self, i):
        x = self.ids[i:i + self.block_size]
        y = self.ids[i + 1:i + 1 + self.block_size]
        return x, y


def build_and_save_dataset(val_fraction: float = 0.1):
    import random
    random.seed(0)

    records = [json.loads(line) for line in DATASET_PATH.open(encoding="utf-8")]
    random.shuffle(records)

    all_tokens = []
    for r in records:
        all_tokens.extend(record_to_tokens(r))

    vocab = Vocab.build(all_tokens)
    ids = torch.tensor(vocab.encode(all_tokens), dtype=torch.long)

    split = int(len(ids) * (1 - val_fraction))
    train_ids, val_ids = ids[:split], ids[split:]

    DATA_DIR.mkdir(exist_ok=True, parents=True)
    vocab.save(VOCAB_PATH)
    torch.save(train_ids, TRAIN_IDS_PATH)
    torch.save(val_ids, VAL_IDS_PATH)

    print(f"Tokenized {len(records)} records into {len(ids)} tokens.")
    print(f"Vocabulary size: {len(vocab)} tokens.")
    print(f"Train tokens: {len(train_ids)} | Val tokens: {len(val_ids)}")
    print(f"Saved: {VOCAB_PATH.name}, {TRAIN_IDS_PATH.name}, {VAL_IDS_PATH.name} in {DATA_DIR}")

    return vocab, train_ids, val_ids


if __name__ == "__main__":
    vocab, train_ids, val_ids = build_and_save_dataset()

    print("\n=== Round-trip sanity check ===")
    sample_tokens = record_to_tokens(json.loads(DATASET_PATH.open(encoding="utf-8").readline()))
    encoded = vocab.encode(sample_tokens)
    decoded = vocab.decode(encoded)
    print("Original tokens :", sample_tokens[:12], "...")
    print("Encoded ids     :", encoded[:12], "...")
    print("Decoded text    :\n" + decoded)
