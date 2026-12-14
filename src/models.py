"""
Model factory for the histopathology project.

Every model takes a normalized (N, 3, 96, 96) batch and returns one logit per
image, shape (N,). Loss is BCEWithLogitsLoss; probabilities come from sigmoid.

Two kinds of model:

* "simple_cnn"  - a small CNN written here and trained from scratch. It is the
                  reference point: how far do we get without transfer learning?
* any timm name - e.g. "resnet18", "efficientnet_b0", "densenet121",
                  "convnext_nano". With pretrained=True the ImageNet weights are
                  downloaded (needs internet) and fine-tuned on our data.
"""

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """
    Four VGG-style blocks: (conv3x3 -> BN -> ReLU) x 2 -> MaxPool.

    Spatial size 96 -> 48 -> 24 -> 12 -> 6, channels 3 -> 32 -> 64 -> 128 -> 256.
    Global average pooling then turns the 6x6x256 map into one 256-vector, and a
    linear layer maps it to a single logit.
    """

    def __init__(self, channels=(32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        layers, c_in = [], 3
        for c in channels:
            layers += [
                nn.Conv2d(c_in, c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
                nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c_in, 1),
        )

    def forward(self, x):
        return self.head(self.features(x)).reshape(-1)


class _FlattenLogits(nn.Module):
    """Wrap a timm model so it returns shape (N,) instead of (N, 1)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x).reshape(-1)


def build_model(name: str, pretrained: bool = True, drop_rate: float = 0.2) -> nn.Module:
    if name == "simple_cnn":
        return SimpleCNN()

    import timm

    try:
        model = timm.create_model(
            name, pretrained=pretrained, num_classes=1, drop_rate=drop_rate
        )
    except RuntimeError as e:
        if "Unknown model" in str(e):
            raise SystemExit(
                f"timm has no model '{name}'. "
                f"List options with: python -c \"import timm; print(timm.list_models('*resnet*'))\""
            ) from e
        raise
    return _FlattenLogits(model)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
