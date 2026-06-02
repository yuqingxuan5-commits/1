"""
数据增强策略 — 针对天气分类的定制化增强
包括：训练增强、验证基础变换、测试时增强(TTA)
"""
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image

from config import IMG_SIZE, WEATHER_AUG_PROB


def _get_normalize():
    """ImageNet 标准化参数（使用预训练模型必须用这个）"""
    return A.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )


def get_train_transform(img_size=IMG_SIZE):
    """
    训练数据增强管道 —— 三阶段：
      1. 几何增强（轻度）—— 保留天气语义
      2. 天气特定增强 ⭐ —— 模拟雨/雪/雾/光照变化
      3. 颜色噪声增强 —— 提升鲁棒性
      4. 正则化
    """
    return A.Compose([
        # === Phase 1: 几何增强 ===
        A.RandomResizedCrop(
            height=img_size, width=img_size,
            scale=(0.8, 1.0), ratio=(0.9, 1.1),
            p=1.0,
        ),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.3, border_mode=0),  # border_mode=0: black fill

        # === Phase 2: 天气特征模拟 (OneOf 随机选一种) ===
        A.OneOf([
            # 阴/雨 — 降低对比度和亮度
            A.RandomBrightnessContrast(
                brightness_limit=(-0.25, 0.15),
                contrast_limit=(-0.3, 0.1),
                p=1.0,
            ),
            # 不同色温场景（晴天暖、阴天冷）
            A.ColorJitter(
                brightness=0.2, contrast=0.2,
                saturation=0.2, hue=0.05,
                p=1.0,
            ),
            # 雨/雪天气模糊
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            # 整体曝光调整
            A.RandomToneCurve(scale=0.1, p=1.0),
        ], p=0.7),

        # === 天气特效（条件性增强） ===
        A.OneOf([
            A.RandomFog(
                fog_coef_lower=0.05, fog_coef_upper=0.25,
                alpha_coef=0.5, p=1.0,
            ),
            A.RandomRain(
                brightness_coefficient=0.9,
                drop_width=1, blur_value=3,
                p=1.0,
            ),
            A.RandomSnow(
                brightness_coeff=2.5,
                snow_point_lower=0.05,
                snow_point_upper=0.2,
                p=1.0,
            ),
        ], p=WEATHER_AUG_PROB),

        # === Phase 3: 噪声与细节增强 ===
        A.OneOf([
            A.GaussNoise(var_limit=(5.0, 30.0), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.3), p=1.0),
            A.ImageCompression(quality_lower=70, quality_upper=100, p=1.0),
        ], p=0.3),

        # === Phase 4: 正则化 ===
        _get_normalize(),
        ToTensorV2(),
    ])


def get_val_transform(img_size=IMG_SIZE):
    """验证/测试标准变换 — 中心裁剪 + 归一化"""
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.CenterCrop(height=img_size, width=img_size),
        _get_normalize(),
        ToTensorV2(),
    ])


def get_tta_transform(img_size=IMG_SIZE):
    """
    测试时增强 (TTA) 管道
    每次调用随机应用一组轻度增强，保持天气特征不变
    """
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.CenterCrop(height=img_size, width=img_size),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=0.1, contrast_limit=0.1, p=0.3,
        ),
        A.Rotate(limit=10, p=0.3, border_mode=0),
        _get_normalize(),
        ToTensorV2(),
    ])


def get_mixed_transform(img_size=IMG_SIZE):
    """
    用于 MixUp/CutMix 训练的基础增强（不含天气特效）
    避免破坏 MixUp 混合后的语义
    """
    return A.Compose([
        A.RandomResizedCrop(
            height=img_size, width=img_size,
            scale=(0.8, 1.0), p=1.0,
        ),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(
            brightness=0.15, contrast=0.15,
            saturation=0.15, hue=0.03,
            p=0.5,
        ),
        _get_normalize(),
        ToTensorV2(),
    ])


# ==================== 转换辅助函数 ====================

def pil_to_numpy(image: Image.Image) -> np.ndarray:
    """PIL Image → numpy array (HWC, RGB)"""
    return np.array(image).astype(np.uint8)


def apply_transform(transform, image: Image.Image):
    """在 PIL Image 上应用 albumentations 变换"""
    return transform(image=pil_to_numpy(image))["image"]


class AlbumentationsTransform:
    """
    适配器：让 albumentations 的 A.Compose 兼容 torchvision 的 ImageFolder
    用法: dataset.transform = AlbumentationsTransform(albumentations_compose)
    """
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img: Image.Image):
        """
        Args:
            img: PIL Image (torchvision 传入的格式)
        Returns:
            torch.Tensor
        """
        return self.transform(image=pil_to_numpy(img))["image"]


def apply_tta_batch(model, image: Image.Image, device, n_aug=8):
    """
    对单张图片执行 TTA 推理

    Args:
        model: PyTorch 模型
        image: PIL Image
        n_aug: TTA 增强次数

    Returns:
        final_probs: 加权平均后的概率向量 (num_classes,)
    """
    import torch
    from config import TTA_ORIGINAL_WEIGHT, TTA_AUG_WEIGHT

    model.eval()
    base_transform = get_val_transform()
    tta_transform = get_tta_transform()

    with torch.no_grad():
        # 原始预测
        orig_tensor = apply_transform(base_transform, image).unsqueeze(0).to(device)
        orig_probs = torch.softmax(model(orig_tensor), dim=1)

        # TTA 预测
        aug_probs = []
        for _ in range(n_aug):
            aug_tensor = apply_transform(tta_transform, image).unsqueeze(0).to(device)
            aug_probs.append(torch.softmax(model(aug_tensor), dim=1))

        aug_probs = torch.stack(aug_probs).mean(dim=0)

        # 加权融合
        final_probs = TTA_ORIGINAL_WEIGHT * orig_probs + TTA_AUG_WEIGHT * aug_probs

    return final_probs.squeeze(0)
