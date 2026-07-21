"""
Train the transformer on the vehicle-diagnostic text corpus.

Loads the tokenized dataset (tokenizer.py), builds the model (transformer.py),
and runs the training loop: repeatedly showing the model batches of "predict
the next token" examples, measuring how wrong it is (cross-entropy loss), and
nudging its weights to reduce that loss (AdamW).

This is a scaled-up version of the ml-advisor prototype: a bigger model
(6 layers / 8 heads / 256 embedding dim vs. the earlier 4/4/192) trained on a
bigger corpus (8,000 records / 73 issue types vs. 4,000 / 45).
"""

import time
from pathlib import Path

import torch

import tokenizer as tok
from transformer import GPT, GPTConfig

HERE = Path(__file__).parent
CHECKPOINT_DIR = HERE.parent / "model_checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "text_model.pt"

# --- hyperparameters ---
BLOCK_SIZE = 192
BATCH_SIZE = 64
MAX_ITERS = 2500
EVAL_INTERVAL = 250
EVAL_ITERS = 50
LEARNING_RATE = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PROMPT_FOR_SAMPLES = "Car: 2018 Honda Civic\nProblem: the battery warning light is lit on the dashboard\nDiagnosis:"


def get_batch(ids: torch.Tensor, block_size: int, batch_size: int):
    max_start = len(ids) - block_size - 1
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([ids[s:s + block_size] for s in starts])
    y = torch.stack([ids[s + 1:s + 1 + block_size] for s in starts])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def estimate_loss(model, train_ids, val_ids):
    model.eval()
    out = {}
    for split_name, ids in [("train", train_ids), ("val", val_ids)]:
        losses = torch.zeros(EVAL_ITERS)
        for i in range(EVAL_ITERS):
            xb, yb = get_batch(ids, BLOCK_SIZE, BATCH_SIZE)
            _, loss = model(xb, yb)
            losses[i] = loss.item()
        out[split_name] = losses.mean().item()
    model.train()
    return out


@torch.no_grad()
def sample_generation(model, vocab, prompt: str):
    prompt_tokens = tok.prompt_to_tokens(prompt)
    ids = torch.tensor([vocab.encode(prompt_tokens)], dtype=torch.long, device=DEVICE)
    out_ids = model.generate(ids, max_new_tokens=80, temperature=0.8, top_k=20)
    return vocab.decode(out_ids[0].tolist())


def save_checkpoint(model, config, vocab):
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "config": config.__dict__,
        "vocab": vocab.token_to_id,
    }, CHECKPOINT_PATH)


def main():
    if not tok.TRAIN_IDS_PATH.exists():
        print("Tokenized dataset not found - building it now...")
        tok.build_and_save_dataset()

    vocab = tok.Vocab.load(tok.VOCAB_PATH)
    train_ids = torch.load(tok.TRAIN_IDS_PATH)
    val_ids = torch.load(tok.VAL_IDS_PATH)
    print(f"Loaded vocab ({len(vocab)} tokens), {len(train_ids)} train / {len(val_ids)} val tokens.")
    print(f"Training on device: {DEVICE}")

    config = GPTConfig(vocab_size=len(vocab), block_size=BLOCK_SIZE, n_layer=6, n_head=8, n_embd=256, dropout=0.1)
    model = GPT(config).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {n_params:,} parameters.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    start_time = time.time()
    for it in range(1, MAX_ITERS + 1):
        xb, yb = get_batch(train_ids, BLOCK_SIZE, BATCH_SIZE)

        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if it % EVAL_INTERVAL == 0 or it == 1 or it == MAX_ITERS:
            losses = estimate_loss(model, train_ids, val_ids)
            elapsed = time.time() - start_time
            print(f"iter {it:5d}/{MAX_ITERS} | train_loss={losses['train']:.4f} | "
                  f"val_loss={losses['val']:.4f} | {elapsed:6.1f}s elapsed")
            sample = sample_generation(model, vocab, PROMPT_FOR_SAMPLES)
            print("  --- sample generation ---")
            print("  " + sample.replace("\n", "\n  "))
            print("  --------------------------")

            # Checkpoint every eval interval, not just at the end, so progress
            # survives an interruption partway through a long training run.
            save_checkpoint(model, config, vocab)

    print(f"\nFinal checkpoint saved to {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
