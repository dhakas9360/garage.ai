"""
Train both vision models on the same synthetic image dataset and compare them.

This is the concrete "from scratch vs. transfer learning" lesson: the
from-scratch CNN has to learn every visual feature - edges, colors, shapes -
purely from our ~4,200 training images. The fine-tuned ResNet18 already knows
general visual features from 1.2 million ImageNet photos, and only has to
learn how *our* 11 classes map onto those already-useful features. Expect
the fine-tuned model to reach higher accuracy, faster, from the same data.

The website only uses the from-scratch CNN. --cnn-only skips the ResNet18 part,
which is slower and downloads weights.
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn

from cnn_from_scratch import SimpleCNN
from dataset import IMAGENET_MEAN, IMAGENET_STD, get_dataloaders
from pretrained_finetune import IMAGE_SIZE as FINETUNE_IMAGE_SIZE
from pretrained_finetune import build_finetune_model

CHECKPOINT_DIR = Path(__file__).parent.parent / "model_checkpoints"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# checkpoint on devices path files 
def train_one_epoch(model, loader, optimizer, loss_fn):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        loss = loss_fn(logits, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(xb)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        preds = model(xb).argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += len(yb)
    return correct / total


def run_training(name, model, train_loader, val_loader, epochs, lr):
    model.to(DEVICE)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    print(f"\n=== Training {name} ===")
    start = time.time()
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        val_acc = evaluate(model, val_loader)
        print(f"  epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_accuracy={val_acc:.3f}")
    elapsed = time.time() - start

    final_acc = evaluate(model, val_loader)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return dict(name=name, val_accuracy=final_acc, seconds=elapsed, params=n_params, trainable_params=n_trainable)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn-only", action="store_true", help="skip the ResNet18 comparison")
    parser.add_argument("--min-accuracy", type=float, default=0.0, help="fail if the CNN's validation accuracy is lower")
    args = parser.parse_args()
    torch.manual_seed(0)

    CHECKPOINT_DIR.mkdir(exist_ok=True)

    # --- from-scratch CNN ---
    train_loader, val_loader, class_names = get_dataloaders(image_size=64, mean=[0.5] * 3, std=[0.5] * 3, batch_size=32)
    print(f"Classes ({len(class_names)}): {class_names}")

    cnn = SimpleCNN(num_classes=len(class_names), image_size=64)
    cnn_result = run_training("CNN from scratch", cnn, train_loader, val_loader, epochs=10, lr=1e-3)
    torch.save({
        "model_state": cnn.state_dict(),
        "class_names": class_names,
        "image_size": 64,
        "mean": [0.5] * 3,
        "std": [0.5] * 3,
    }, CHECKPOINT_DIR / "cnn_scratch.pt")
    if cnn_result["val_accuracy"] < args.min_accuracy:
        raise SystemExit(f"CNN accuracy {cnn_result['val_accuracy']:.3f} is below {args.min_accuracy}")
    if args.cnn_only:
        return

    # --- fine-tuned ResNet18 (different input size/normalization) ---
    ft_train_loader, ft_val_loader, _ = get_dataloaders(
        image_size=FINETUNE_IMAGE_SIZE, mean=IMAGENET_MEAN, std=IMAGENET_STD, batch_size=32)

    finetune_model = build_finetune_model(num_classes=len(class_names))
    finetune_result = run_training("Fine-tuned ResNet18", finetune_model, ft_train_loader, ft_val_loader, epochs=5, lr=1e-3)
    torch.save({
        "model_state": finetune_model.state_dict(),
        "class_names": class_names,
        "image_size": FINETUNE_IMAGE_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
    }, CHECKPOINT_DIR / "resnet_finetune.pt")

    print("\n=== Comparison ===")
    print(f"{'Model':<22} {'Val accuracy':>12} {'Time (s)':>10} {'Total params':>14} {'Trainable':>12}")
    for r in (cnn_result, finetune_result):
        print(f"{r['name']:<22} {r['val_accuracy']:>12.3f} {r['seconds']:>10.1f} "
              f"{r['params']:>14,} {r['trainable_params']:>12,}")


if __name__ == "__main__":
    main()
