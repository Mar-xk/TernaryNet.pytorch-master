from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


MNIST_NORMALIZE = ((0.5,), (0.5,))
CIFAR10_NORMALIZE = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))


def _mnist_transforms(input_size: int, training: bool):
    steps = []
    if input_size != 28:
        steps.append(transforms.Resize((input_size, input_size)))
    if training and input_size == 32:
        steps.append(transforms.RandomCrop(input_size, padding=2))
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(*MNIST_NORMALIZE),
        ]
    )
    return transforms.Compose(steps)


def _cifar10_transforms(training: bool):
    steps = []
    if training:
        steps.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        )
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(*CIFAR10_NORMALIZE),
        ]
    )
    return transforms.Compose(steps)


def build_transforms(task, training: bool):
    if task.dataset == "mnist":
        return _mnist_transforms(task.input_size, training)
    if task.dataset == "cifar10":
        return _cifar10_transforms(training)
    raise ValueError(f"Unsupported dataset: {task.dataset}")


def build_dataset(task, training: bool, data_root: str):
    root = Path(data_root)
    transform = build_transforms(task, training)
    if task.dataset == "mnist":
        return datasets.MNIST(root=root, train=training, transform=transform, download=True)
    if task.dataset == "cifar10":
        return datasets.CIFAR10(root=root, train=training, transform=transform, download=True)
    raise ValueError(f"Unsupported dataset: {task.dataset}")


def create_loaders(task, args):
    train_dataset = build_dataset(task, True, args.data_root)
    test_dataset = build_dataset(task, False, args.data_root)
    pin_memory = args.device.startswith("cuda")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size or task.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size or task.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader
