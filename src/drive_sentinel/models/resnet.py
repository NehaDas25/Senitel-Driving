"""ResNet backbones for per-frame spatial encoding.

`resnet50` follows the He et al. 2016 bottleneck design (3-4-6-3).
`resnet18_lite` is a slimmer residual stack used for the CPU demo so
`make train` finishes in minutes without ImageNet weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.down = None
        if stride != 1 or in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        if self.down is not None:
            identity = self.down(x)
        return F.relu(out + identity, inplace=True)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_ch: int, mid_ch: int, stride: int = 1) -> None:
        super().__init__()
        out_ch = mid_ch * self.expansion
        self.conv1 = nn.Conv2d(in_ch, mid_ch, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, mid_ch, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_ch)
        self.conv3 = nn.Conv2d(mid_ch, out_ch, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.down = None
        if stride != 1 or in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = F.relu(self.bn2(self.conv2(out)), inplace=True)
        out = self.bn3(self.conv3(out))
        if self.down is not None:
            identity = self.down(x)
        return F.relu(out + identity, inplace=True)


class ResNetEncoder(nn.Module):
    """Spatial encoder that maps a single RGB frame to a vector."""

    def __init__(self, variant: str = "resnet18_lite", embed_dim: int = 128) -> None:
        super().__init__()
        self.variant = variant
        self.embed_dim = embed_dim
        if variant == "resnet50":
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
            )
            self.in_ch = 64
            self.layer1 = self._make_bottleneck(64, 3, stride=1)
            self.layer2 = self._make_bottleneck(128, 4, stride=2)
            self.layer3 = self._make_bottleneck(256, 6, stride=2)
            self.layer4 = self._make_bottleneck(512, 3, stride=2)
            feat = 2048
        elif variant == "resnet18_lite":
            # 3-stage residual CNN; good inductive bias, tiny enough for CPU.
            self.stem = nn.Sequential(
                nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
            )
            self.in_ch = 32
            self.layer1 = self._make_basic(32, 2, stride=1)
            self.layer2 = self._make_basic(64, 2, stride=2)
            self.layer3 = self._make_basic(128, 2, stride=2)
            self.layer4 = nn.Identity()
            feat = 128
        else:
            raise ValueError(f"Unknown backbone: {variant}")

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat, embed_dim),
            nn.ReLU(inplace=True),
        )

    def _make_basic(self, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(self.in_ch, out_ch, stride)]
        self.in_ch = out_ch
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_ch, out_ch))
        return nn.Sequential(*layers)

    def _make_bottleneck(self, mid_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [Bottleneck(self.in_ch, mid_ch, stride)]
        self.in_ch = mid_ch * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.in_ch, mid_ch))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W)
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        return self.proj(x)
