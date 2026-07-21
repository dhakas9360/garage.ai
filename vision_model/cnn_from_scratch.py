"""
A convolutional neural network (CNN) built from scratch for image classification.

Why not just flatten the image into a vector and feed it to `nn.Linear` layers
(like the bag-of-words classifier in fundamentals/02)? Because a fully
connected layer treats every pixel as unrelated to its neighbors and has a
separate weight for every single pixel position - it has no idea that
"a red blob in the top-left" and "the same red blob shifted 3 pixels right"
are basically the same feature. Convolution fixes this: a small learned
filter (e.g. 3x3) slides across the whole image reusing the *same* weights
everywhere, so it learns to detect a pattern (an edge, a curve, a blob of
color) regardless of where it appears - exactly what we need here, since our
icons are randomly positioned and rotated.

Architecture: three blocks of [Conv2d -> ReLU -> MaxPool], each block
detecting more complex/abstract patterns than the last (edges -> shapes ->
whole icons), then flatten and classify with a couple of Linear layers.
"""

import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int, image_size: int = 64):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: learn simple local patterns (edges, color blobs).
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # halves spatial size: 64 -> 32

            # Block 2: combine block-1 patterns into slightly bigger shapes.
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # 32 -> 16

            # Block 3: combine those into whole-icon-level features.
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # 16 -> 8
        )

        reduced_size = image_size // 8  # three halvings from the three MaxPool layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * reduced_size * reduced_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),  # raw class scores ("logits")
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


if __name__ == "__main__":
    import torch

    model = SimpleCNN(num_classes=11)
    batch = torch.randn(4, 3, 64, 64)  # (batch, channels, height, width)
    logits = model(batch)
    print("logits shape:", logits.shape, "(batch, num_classes)")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {n_params:,} parameters.")
