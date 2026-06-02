"""
天气图像分类 — 全局配置文件
所有超参数集中管理，方便比赛调参
"""
import os
from pathlib import Path

# ==================== 路径配置 ====================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"       # 把比赛测试集图片放在 datasets/test/ 下

CHECKPOINT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"
SUBMISSION_DIR = BASE_DIR / "submissions"

for d in [CHECKPOINT_DIR, LOG_DIR, SUBMISSION_DIR]:
    d.mkdir(exist_ok=True)

# ==================== 数据参数 ====================
CLASS_NAMES = ["cloudy", "rainy", "snowy", "sunny"]
NUM_CLASSES = len(CLASS_NAMES)

# 原始图像尺寸 600x400，缩放后训练
IMG_SIZE = 224            # ConvNeXt / Swin 标准输入
IMG_SIZE_LARGE = 384      # 如果用大图微调最后几轮

# ==================== 类别权重（应对cloudy偏少） ====================
# 基于样本数计算：权重 = 总样本 / (类别数 * 该类样本数)
SAMPLE_COUNTS = {"cloudy": 388, "rainy": 727, "snowy": 703, "sunny": 605}
TOTAL_SAMPLES = sum(SAMPLE_COUNTS.values())
CLASS_WEIGHTS = {
    cls: TOTAL_SAMPLES / (NUM_CLASSES * cnt)
    for cls, cnt in SAMPLE_COUNTS.items()
}
# => cloudy: 1.56, rainy: 0.83, snowy: 0.86, sunny: 1.00

# ==================== 训练超参数 ====================
SEED = 42
NUM_EPOCHS = 80
BATCH_SIZE = 32           # 根据GPU显存调整
NUM_WORKERS = 4           # Windows建议<=4

# 优化器
OPTIMIZER = "AdamW"
BASE_LR = 5e-5            # backbone 学习率
HEAD_LR = 2e-4            # classifier head 学习率
WEIGHT_DECAY = 0.05       # AdamW 权重衰减
BETAS = (0.9, 0.999)

# 调度器
SCHEDULER = "CosineAnnealingWarmRestarts"
T_0 = 10                  # 首次重启周期
T_MULT = 2                # 每次重启周期倍增
ETA_MIN = 1e-6            # 最低学习率
WARMUP_EPOCHS = 5         # 线性预热轮数

# 损失函数
LABEL_SMOOTHING = 0.1     # 标签平滑
USE_CENTER_LOSS = False   # 是否启用 Center Loss（需要额外显存）
CENTER_LOSS_WEIGHT = 0.3
USE_FOCAL_LOSS = False    # 如果类别严重不均衡设为 True
FOCAL_GAMMA = 2.0

# ==================== 正则化 ====================
DROP_PATH_RATE = 0.1      # Stochastic Depth (ConvNeXt/Swin)
DROPOUT_RATE = 0.3        # Classifier Dropout
WEIGHT_DECAY_BIAS = 0.0   # bias 和 norm 的 weight decay
GRAD_CLIP_NORM = 1.0      # 梯度裁剪
EMA_DECAY = 0.999         # Exponential Moving Average

# ==================== 数据增强 ====================
# 几何增强
RANDOM_CROP_SCALE = (0.8, 1.0)
ROTATE_LIMIT = 15

# 颜色增强
COLOR_JITTER = dict(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)

# 天气模拟增强概率
WEATHER_AUG_PROB = 0.5

# MixUp / CutMix（需要 timm 支持）
MIXUP_ALPHA = 0.2
CUTMIX_ALPHA = 1.0
MIXUP_PROB = 0.5          # 使用 MixUp/CutMix 的概率

# ==================== 训练策略 ====================
# 分阶段微调
FREEZE_EPOCHS = 5         # Phase 1: 只训练 head
UNFREEZE_EPOCHS = 30      # Phase 2: 解冻 backbone 后 2/3
# Phase 3: 解冻全部（FREEZE_EPOCHS + UNFREEZE_EPOCHS 之后）

# ==================== 验证与早停 ====================
VAL_SPLIT = 0.2           # 从训练集中划分 20% 做验证
EARLY_STOP_PATIENCE = 20
EARLY_STOP_METRIC = "val_f1"  # macro_f1 早停

# K-Fold 交叉验证
USE_K_FOLD = False        # 设为 True 时启用 5-fold
N_FOLDS = 5

# ==================== TTA ====================
TTA_N_AUG = 8             # TTA 增强次数
TTA_ORIGINAL_WEIGHT = 0.4 # 原始预测权重
TTA_AUG_WEIGHT = 0.6      # 增强预测权重

# ==================== 模型 ====================
# 可选: convnext_base, convnextv2_base, tf_efficientnetv2_m,
#       swin_base_patch4_window7_224, mobilenetv3_large_100
MODEL_NAME = "convnextv2_base"
PRETRAINED = True

# 模型集成（用于 ensemble.py）
ENSEMBLE_MODELS = [
    "convnextv2_base",
    "swin_base_patch4_window7_224",
    "tf_efficientnetv2_m",
]

# ==================== 推理 ====================
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
BEST_CHECKPOINT = CHECKPOINT_DIR / "best_model.pth"
