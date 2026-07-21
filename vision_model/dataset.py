"""
Load the synthetic labeled images into PyTorch-ready train/validation splits.

Images live in data/images/raw/<class_name>/*.png - exactly the folder
layout `torchvision.datasets.ImageFolder` expects, so it handles the
"walk folders, assign each subfolder a class index" bookkeeping for us.
"""

from pathlib import Path

import torch
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).parent.parent / "data" / "images" / "raw"

# ImageNet mean/std - required for the pretrained ResNet18 (it was trained
# with inputs normalized this way, so we must match it for fine-tuning to
# work well). The from-scratch CNN doesn't care and uses a simpler 0.5/0.5.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_dataloaders(image_size: int, mean, std, batch_size: int = 32, val_fraction: float = 0.15, seed: int = 0):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    full_dataset = datasets.ImageFolder(root=str(DATA_DIR), transform=transform)
    class_names = full_dataset.classes

    n_val = int(len(full_dataset) * val_fraction)
    n_train = len(full_dataset) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = torch.utils.data.random_split(full_dataset, [n_train, n_val], generator=generator)

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, class_names


if __name__ == "__main__":
    train_loader, val_loader, class_names = get_dataloaders(image_size=64, mean=[0.5] * 3, std=[0.5] * 3)
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")
    xb, yb = next(iter(train_loader))
    print(f"One batch: images {xb.shape}, labels {yb.shape}")
