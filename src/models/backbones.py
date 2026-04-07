"""Backbone architectures: ResNet-32 (CIFAR), ResNet-50 (ImageNet-scale)."""
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# ResNet for CIFAR (32-layer by default)
# Following: https://arxiv.org/abs/1512.03385
# ============================================================

class BasicBlock(nn.Module):
    """Basic residual block for CIFAR ResNets."""
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNetCIFAR(nn.Module):
    """ResNet for CIFAR (32x32 images). Depth = 6*n + 2.

    Attributes:
        feat_dim: Output feature dimension.
        last_block: Reference to the last residual block group (for Stage-2 finetuning).
    """

    def __init__(self, num_blocks_per_group: int = 5, num_classes: int = 100):
        super().__init__()
        self.in_planes = 16
        block = BasicBlock

        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, num_blocks_per_group, stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks_per_group, stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks_per_group, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.feat_dim = 64 * block.expansion

        # Reference to last block for selective unfreezing in Stage 2
        self.last_block = self.layer3

        self._init_weights()

    def _make_layer(self, block, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input images (B, 3, 32, 32).
            return_features: If True, return features before global pooling as well.

        Returns:
            features: (B, feat_dim) global-average-pooled features.
        """
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        features = out.view(out.size(0), -1)
        return features


# ============================================================
# ResNet-50 for ImageNet-scale datasets
# ============================================================

class Bottleneck(nn.Module):
    """Bottleneck block for ResNet-50/101/152."""
    expansion = 4

    def __init__(self, in_planes: int, planes: int, stride: int = 1,
                 downsample: Optional[nn.Module] = None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = F.relu(out)
        return out


class ResNet50(nn.Module):
    """ResNet-50 for ImageNet-scale datasets (224x224).

    Attributes:
        feat_dim: Output feature dimension (2048).
        last_block: Reference to layer4 for Stage-2 finetuning.
    """

    def __init__(self):
        super().__init__()
        self.in_planes = 64
        block = Bottleneck
        layers = [3, 4, 6, 3]

        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.feat_dim = 512 * block.expansion

        self.last_block = self.layer4
        self._init_weights()

    def _make_layer(self, block, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, planes * block.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.in_planes, planes, stride, downsample)]
        self.in_planes = planes * block.expansion
        for _ in range(1, num_blocks):
            layers.append(block(self.in_planes, planes))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        features = out.view(out.size(0), -1)
        return features


# ============================================================
# Factory
# ============================================================

def build_backbone(name: str, **kwargs) -> nn.Module:
    """Build a backbone by name.

    Args:
        name: One of 'resnet32_cifar', 'resnet50'.
        **kwargs: Passed to the backbone constructor.

    Returns:
        A backbone module with `feat_dim` and `last_block` attributes.
    """
    if name == "resnet32_cifar":
        return ResNetCIFAR(num_blocks_per_group=5, **kwargs)
    elif name == "resnet50":
        return ResNet50(**kwargs)
    elif name == "resnet50_torchvision":
        import torchvision.models as tvm
        model = tvm.resnet50(weights=None)
        feat_dim = model.fc.in_features
        model.fc = nn.Identity()
        model.feat_dim = feat_dim
        model.last_block = model.layer4
        return model
    else:
        raise ValueError(f"Unknown backbone: {name}. Choose from: resnet32_cifar, resnet50, resnet50_torchvision")
