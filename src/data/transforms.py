"""Data augmentation transforms for CIFAR and ImageNet-scale datasets."""
from typing import Tuple

from torchvision import transforms


# ============================================================
# CIFAR transforms
# ============================================================

def cifar_train_transform(img_size: int = 32) -> transforms.Compose:
    """Standard CIFAR training augmentation."""
    return transforms.Compose([
        transforms.RandomCrop(img_size, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010],
        ),
    ])


def cifar_test_transform(img_size: int = 32) -> transforms.Compose:
    """Standard CIFAR test transform (no augmentation)."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010],
        ),
    ])


class TwoCropTransform:
    """Create two random augmented views of the same image (for SupCon)."""

    def __init__(self, base_transform: transforms.Compose):
        self.base_transform = base_transform

    def __call__(self, x):
        return [self.base_transform(x), self.base_transform(x)]


def cifar_supcon_transform(img_size: int = 32) -> TwoCropTransform:
    """Two-view augmentation for supervised contrastive learning on CIFAR."""
    base = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010],
        ),
    ])
    return TwoCropTransform(base)


# ============================================================
# ImageNet-scale transforms
# ============================================================

def imagenet_train_transform(img_size: int = 224) -> transforms.Compose:
    """Standard ImageNet training augmentation."""
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def imagenet_test_transform(img_size: int = 224) -> transforms.Compose:
    """Standard ImageNet validation/test transform."""
    resize_size = int(img_size / 0.875)  # 256 for 224
    return transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def imagenet_supcon_transform(img_size: int = 224) -> TwoCropTransform:
    """Two-view augmentation for supervised contrastive learning on ImageNet."""
    base = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    return TwoCropTransform(base)


def get_transform(dataset_name: str, split: str, supcon: bool = False):
    """Factory for transforms.

    Args:
        dataset_name: 'cifar10', 'cifar100', 'imagenet_lt', 'places_lt', 'inat'.
        split: 'train' or 'test'.
        supcon: If True, return two-view transform for SupCon.
    """
    is_cifar = dataset_name in ("cifar10", "cifar100", "cifar10_lt", "cifar100_lt")

    if split == "train":
        if supcon:
            return cifar_supcon_transform() if is_cifar else imagenet_supcon_transform()
        return cifar_train_transform() if is_cifar else imagenet_train_transform()
    else:
        return cifar_test_transform() if is_cifar else imagenet_test_transform()
