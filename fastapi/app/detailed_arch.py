"""
Shared Detailed Design architecture and preprocessing for RetinaScreen:
  - Preprocessing: Center crop (800x800 or 500x500) -> Resize (448x448, Task 1 only) -> Colour normalise
  - Task 1 (Quality): EfficientNet-B0 (800->448) + EfficientNet-B0 (500->448) + ML-EfficientNet-B0
  - Task 2 (Referable DR): ResNet-18 (800x800) + EfficientNet-B0 (800x800) + ML-EfficientNet-B0 (800x800),
      5-fold CV top-3 ensemble by AUROC
  - Task 3 (DME): EfficientNet-B0 + ML-EfficientNet-B0 (initialized from Task 2 weights) + TTA on ML-EfficientNet-B0
  - Screening Decision Rule: Quality gate first -> Retake / Refer to specialist / Normal
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
_TO_TENSOR = transforms.ToTensor()
_IMAGENET_NORM = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def center_crop_square_and_scale(img: Image.Image, target_size: int) -> Image.Image:
    """
    Center-crops the image to its largest centered square (preserving aspect ratio)
    and scales to `target_size x target_size` (800 or 500 per Detailed Design).
    """
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = img.crop((left, top, left + side, top + side))
    if cropped.size != (target_size, target_size):
        cropped = cropped.resize((target_size, target_size), Image.Resampling.BILINEAR)
    return cropped


def colour_normalise_tensor(rgb_img: Image.Image) -> torch.Tensor:
    """
    Removes camera/lab lighting bias via fast separable local illumination subtraction
    inside the retinal foreground while keeping black borders dark, then applies ImageNet norm.
    """
    tensor = _TO_TENSOR(rgb_img)  # [3, H, W] in [0, 1]
    fg_mask = (tensor.max(dim=0, keepdim=True).values > 0.06).float()
    # Separable 51x51 box filter (25x faster than 2D 51x51 avg_pool2d on CPU)
    x4d = tensor.unsqueeze(0)
    local_bg = F.avg_pool2d(
        F.avg_pool2d(x4d, kernel_size=(1, 51), stride=1, padding=(0, 25)),
        kernel_size=(51, 1),
        stride=1,
        padding=(25, 0),
    ).squeeze(0)
    leveled = torch.clamp(0.5 + (tensor - local_bg), 0.0, 1.0)
    normalized_rgb = (0.65 * leveled + 0.35 * tensor) * fg_mask
    return _IMAGENET_NORM(normalized_rgb)


def preprocess_task1_800_to_448(img: Image.Image) -> torch.Tensor:
    cropped = center_crop_square_and_scale(img, 800)
    resized = cropped.resize((448, 448), Image.Resampling.BILINEAR)
    return colour_normalise_tensor(resized)


def preprocess_task1_500_to_448(img: Image.Image) -> torch.Tensor:
    cropped = center_crop_square_and_scale(img, 500)
    resized = cropped.resize((448, 448), Image.Resampling.BILINEAR)
    return colour_normalise_tensor(resized)


def preprocess_800(img: Image.Image) -> torch.Tensor:
    cropped = center_crop_square_and_scale(img, 800)
    return colour_normalise_tensor(cropped)


# ---------------- MODEL ARCHITECTURES ----------------


class ResNet18Binary(nn.Module):
    """ResNet-18 binary classifier for Task 2 (Referable DR), 800x800 input."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 1),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        b = self.backbone
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        x = b.avgpool(x)
        return torch.flatten(x, 1)

    def forward_from_features(self, feat: torch.Tensor) -> torch.Tensor:
        return self.backbone.fc(feat).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).squeeze(-1)

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.backbone.layer4[-1]


class EfficientNetB0Binary(nn.Module):
    """EfficientNet-B0 binary classifier for Tasks 1, 2, and 3."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 1),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        return torch.flatten(x, 1)

    def forward_from_features(self, feat: torch.Tensor) -> torch.Tensor:
        return self.backbone.classifier(feat).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).squeeze(-1)

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.backbone.features[-1]


class MLEfficientNetB0Binary(nn.Module):
    """
    Multi-Level EfficientNet-B0 combining global-pooled features from stages 4 (80ch),
    6 (192ch), and 8 (1280ch) -> 1552-dim multilevel representation -> binary head.
    """

    MULTILEVEL_DIM = 80 + 192 + 1280

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        base = models.efficientnet_b0(weights=weights)
        self.features = base.features
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.MULTILEVEL_DIM, 1),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        f4 = None
        f6 = None
        for idx, block in enumerate(self.features):
            x = block(x)
            if idx == 4:
                f4 = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
            elif idx == 6:
                f6 = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        f8 = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        return torch.cat([f4, f6, f8], dim=1)

    def forward_from_features(self, feat: torch.Tensor) -> torch.Tensor:
        return self.classifier(feat).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.extract_features(x)
        return self.forward_from_features(feat)

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.features[-1]


def build_tta_views(tensor_bchw: torch.Tensor) -> list[torch.Tensor]:
    """
    Generates 4 deterministic Test-Time Augmentation views (original, H-flip, V-flip, rot90)
    used for Task 3 ML-EfficientNet-B0 stability.
    """
    return [
        tensor_bchw,
        torch.flip(tensor_bchw, dims=[3]),
        torch.flip(tensor_bchw, dims=[2]),
        torch.rot90(tensor_bchw, k=1, dims=[2, 3]),
    ]


@dataclass(frozen=True)
class ScreeningDecision:
    decision: Literal["Retake image", "Refer to specialist", "Normal"]
    reason: str
    quality_good_prob: float
    quality_is_good: bool
    rdr_prob: float | None
    rdr_positive: bool | None
    dme_prob: float | None
    dme_positive: bool | None
