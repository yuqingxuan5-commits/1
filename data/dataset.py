"""
数据集加载与划分 — 支持 ImageFolder 格式
"""
import os
import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler, WeightedRandomSampler
from torchvision import datasets

from config import (
    TRAIN_DIR, TEST_DIR, CLASS_NAMES, BATCH_SIZE, NUM_WORKERS,
    VAL_SPLIT, SEED, SAMPLE_COUNTS, TOTAL_SAMPLES, NUM_CLASSES,
)
from .transforms import AlbumentationsTransform, get_train_transform, get_val_transform


def get_class_weights():
    """
    计算类别权重（用于 WeightedRandomSampler 或 Loss 加权）
    公式: w_c = total / (n_classes * n_c)
    """
    weights = torch.tensor([
        TOTAL_SAMPLES / (NUM_CLASSES * SAMPLE_COUNTS[cls])
        for cls in CLASS_NAMES
    ], dtype=torch.float)
    return weights


def train_val_split(dataset, val_split=VAL_SPLIT, seed=SEED):
    """
    按 stratified split 划分训练集和验证集
    返回 train_indices, val_indices
    """
    targets = dataset.targets
    train_idx, val_idx = [], []

    labels = np.array(targets)
    for class_id in range(len(CLASS_NAMES)):
        class_indices = np.where(labels == class_id)[0]
        np.random.seed(seed + class_id)
        np.random.shuffle(class_indices)

        split_point = int(len(class_indices) * (1 - val_split))
        # 确保每类至少留 1 个
        if split_point == 0:
            split_point = 1
        elif split_point == len(class_indices):
            split_point = len(class_indices) - 1

        train_idx.extend(class_indices[:split_point].tolist())
        val_idx.extend(class_indices[split_point:].tolist())

    np.random.seed(seed)
    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)

    return train_idx, val_idx


def create_dataloaders(
    train_transform=None,
    val_transform=None,
    batch_size=BATCH_SIZE,
    val_split=VAL_SPLIT,
    use_weighted_sampler=True,
):
    """
    创建训练集和验证集的 DataLoader

    Args:
        use_weighted_sampler: 对 'cloudy' 类欠采样权重，缓解类别不平衡
    Returns:
        train_loader, val_loader
    """
    if train_transform is None:
        train_transform = get_train_transform()
    if val_transform is None:
        val_transform = get_val_transform()

    # 加载 ImageFolder 数据集
    full_dataset = datasets.ImageFolder(
        root=str(TRAIN_DIR),
    )
    # 用文件列表顺序确认类别映射
    print(f"[Data] 类别映射: {full_dataset.class_to_idx}")
    print(f"[Data] 总图片数: {len(full_dataset)}")

    # 划分训练/验证
    train_idx, val_idx = train_val_split(full_dataset, val_split=val_split)

    # 分别应用不同的 transform
    train_dataset = copy.copy(full_dataset)
    train_dataset.transform = AlbumentationsTransform(train_transform)
    train_dataset.samples = [full_dataset.samples[i] for i in train_idx]
    train_dataset.targets = [full_dataset.targets[i] for i in train_idx]
    # 修正 imgs 属性（torchvision 兼容性）
    train_dataset.imgs = train_dataset.samples

    val_dataset = copy.copy(full_dataset)
    val_dataset.transform = AlbumentationsTransform(val_transform)
    val_dataset.samples = [full_dataset.samples[i] for i in val_idx]
    val_dataset.targets = [full_dataset.targets[i] for i in val_idx]
    val_dataset.imgs = val_dataset.samples

    print(f"[Data] 训练集: {len(train_dataset)}  验证集: {len(val_dataset)}")

    # 类别分布统计
    train_labels = [full_dataset.targets[i] for i in train_idx]
    for cid, cname in enumerate(CLASS_NAMES):
        print(f"       {cname}: 训练={train_labels.count(cid)}")

    # WeightedRandomSampler — 让 cloudy 类被采样更多
    train_loader = None
    if use_weighted_sampler:
        class_weights = get_class_weights()
        sample_weights = [class_weights[t].item() for t in train_dataset.targets]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            drop_last=True,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            drop_last=True,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    return train_loader, val_loader


def create_test_loader(batch_size=BATCH_SIZE * 2):
    """
    加载测试集图片（datasets/test/ 下的图片）
    等你的测试集放进去后就能用

    测试集目录格式:
        datasets/test/
            img001.jpg
            img002.jpg
            ...
    """
    if not TEST_DIR.exists():
        print(f"[Data] 测试集目录不存在: {TEST_DIR}")
        print("[Data] 请将测试图片放到 datasets/test/ 下")
        return None

    # 支持两种格式：
    # 1. 直接放图片 datasets/test/*.jpg（无标签）
    # 2. ImageFolder 格式 datasets/test/{class}/*.jpg（有标签对比）

    subdirs = [d for d in TEST_DIR.iterdir() if d.is_dir()]
    if subdirs:
        # ImageFolder 格式（有子目录）
        dataset = datasets.ImageFolder(
            root=str(TEST_DIR),
            transform=get_val_transform(),
        )
        print(f"[Data] 测试集 (ImageFolder): {len(dataset)} 张")
    else:
        # 纯图片文件夹
        from PIL import Image

        img_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        img_paths = sorted([
            p for p in TEST_DIR.iterdir()
            if p.suffix.lower() in img_extensions
        ])

        if not img_paths:
            print(f"[Data] 测试集目录下没有图片: {TEST_DIR}")
            return None

        print(f"[Data] 测试集 (纯图片): {len(img_paths)} 张")

        # 构造一个伪 ImageFolder 兼容 predict.py
        class TestDataset(torch.utils.data.Dataset):
            def __init__(self, paths, transform):
                self.paths = paths
                self.transform = transform

            def __len__(self):
                return len(self.paths)

            def __getitem__(self, idx):
                from PIL import Image
                img = Image.open(self.paths[idx]).convert("RGB")
                img = self.transform(image=pil_to_array(img))["image"]
                return img, 0  # dummy label

            @property
            def samples(self):
                return [(str(p), 0) for p in self.paths]

        dataset = TestDataset(img_paths, get_val_transform())

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    return loader


def pil_to_array(img):
    """PIL Image → numpy array (HWC, RGB)"""
    import numpy as np
    return np.array(img).astype(np.uint8)


def create_kfold_dataloaders(
    fold=0,
    n_folds=5,
    batch_size=BATCH_SIZE,
    seed=SEED,
):
    """
    创建 K-Fold CV 的 train/val DataLoader
    """
    from sklearn.model_selection import StratifiedKFold

    full_dataset = datasets.ImageFolder(
        root=str(TRAIN_DIR),
        transform=get_train_transform(),
    )
    labels = [s[1] for s in full_dataset.samples]

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    all_splits = list(skf.split(full_dataset.samples, labels))
    train_idx, val_idx = all_splits[fold]

    train_dataset = copy.copy(full_dataset)
    train_dataset.transform = AlbumentationsTransform(get_train_transform())
    train_dataset.samples = [full_dataset.samples[i] for i in train_idx]
    train_dataset.targets = [full_dataset.targets[i] for i in train_idx]
    train_dataset.imgs = train_dataset.samples

    val_dataset = copy.copy(full_dataset)
    val_dataset.transform = AlbumentationsTransform(get_val_transform())
    val_dataset.samples = [full_dataset.samples[i] for i in val_idx]
    val_dataset.targets = [full_dataset.targets[i] for i in val_idx]
    val_dataset.imgs = val_dataset.samples

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size * 2, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    return train_loader, val_loader
