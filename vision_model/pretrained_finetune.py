"""
Fine-tuning a pretrained vision model, for comparison against the from-scratch CNN.

ResNet18 was already trained on ImageNet - 1.2 million real photos across
1000 categories - so its early layers already know how to detect edges,
textures, and shapes in general. Instead of learning that from zero (which
needs lots of data), we freeze those layers and only retrain the final
classification layer to recognize *our* 11 classes. This is "transfer
learning": reusing knowledge learned from a different, much bigger problem.

This should train faster and generalize better than the from-scratch CNN
given how little data we have - that comparison is the point of building
both.
"""

import torch.nn as nn
from torchvision import models

IMAGE_SIZE = 224  # the input size ResNet18 was trained on


def build_finetune_model(num_classes: int):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Freeze every existing layer's weights - we don't want to destroy the
    # general-purpose features it already learned from ImageNet.
    for param in model.parameters():
        param.requires_grad = False

    # Replace the final layer (originally mapping to 1000 ImageNet classes)
    # with a fresh one mapping to our 11 classes. New layers are trainable
    # by default, so this becomes the only part of the network that learns.
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model


if __name__ == "__main__":
    import torch

    model = build_finetune_model(num_classes=11)
    batch = torch.randn(4, 3, IMAGE_SIZE, IMAGE_SIZE)
    logits = model(batch)
    print("logits shape:", logits.shape, "(batch, num_classes)")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,} | Trainable (unfrozen): {trainable_params:,}")
