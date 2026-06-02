# 🌤️ 天气图像分类 — Weather Classification

> 基于 PyTorch + timm 的天气四分类（cloudy / rainy / snowy / sunny）比赛方案

---

## 📁 项目结构

```
weather-classifier/
├── config.py                # 全局配置（所有超参数集中管理）
├── train.py                 # 训练入口（分阶段微调 + EMA + 早停）
├── predict.py               # 推理入口（单图/批量 + TTA）
├── ensemble.py              # 模型集成推理
│
├── data/
│   ├── __init__.py
│   ├── dataset.py           # 数据集加载、Stratified Split、Weighted Sampler
│   └── transforms.py        # 数据增强（天气特效、训练/验证/TTA管道）
│
├── models/
│   ├── __init__.py
│   └── model.py             # 模型创建、分类头替换、EMA、Center Loss
│
├── utils/
│   ├── __init__.py
│   ├── metrics.py           # 评估指标（Acc、Macro F1、混淆矩阵）
│   └── logger.py            # TensorBoard + 文件日志
│
├── datasets/                # 训练数据（按类别分文件夹）
│   └── train/
│       ├── cloudy/
│       ├── rainy/
│       ├── snowy/
│       └── sunny/
│
├── checkpoints/             # 模型权重保存
├── logs/                    # TensorBoard 日志
├── submissions/             # 预测结果输出
├── requirements.txt
└── README.md
```

---

## 🚀 快速开始

### 1. 环境安装

```bash
pip install -r requirements.txt
```

### 2. 确认数据格式

数据集已按 ImageFolder 格式存放：

```
datasets/train/
├── cloudy/    (388 张)
├── rainy/     (727 张)
├── snowy/     (703 张)
└── sunny/     (605 张)
```

### 3. 训练模型

**标准训练（推荐）**:
```bash
python train.py
```

**使用不同模型**:
```bash
python train.py --model swin_base_patch4_window7_224 --epochs 60 --batch_size 32
```

**自定义超参数**:
```bash
python train.py --model convnextv2_base --epochs 80 --batch_size 32 --lr 5e-5 --head_lr 2e-4
```

### 4. 监控训练过程

```bash
tensorboard --logdir logs
```

---

## 🧪 推理

**单张图片预测**:
```bash
python predict.py --input path/to/image.jpg
```

**批量预测整个目录**:
```bash
python predict.py --input path/to/test_dir --output submissions/result.json --display
```

**启用测试时增强 (TTA)**:
```bash
python predict.py --input path/to/image.jpg --tta --tta_n 16
```

---

## 🧬 模型集成

```bash
python ensemble.py \
  --input path/to/test_dir \
  --output submissions/ensemble_result.json \
  --configs convnextv2_base=checkpoints/convnext_best.pth=2.0 \
             swin_base_patch4_window7_224=checkpoints/swin_best.pth=1.5 \
             tf_efficientnetv2_m=checkpoints/efficientnet_best.pth=1.0
```

---

## 🎯 技术方案亮点

| 策略 | 说明 |
|------|------|
| **分阶段微调** | Phase 1: 冻结backbone→Phase 2: 解冻部分→Phase 3: 全量微调 |
| **天气特效增强** | 利用 albumentations 模拟雨、雪、雾、光照变化 |
| **差异化学习率** | 底层0.1x~高层1.0x，head 5x 学习率 |
| **Label Smoothing** | ε=0.1，防止过拟合，提升泛化 |
| **EMA** | 指数移动平均，验证时用平滑权重 |
| **Weighted Sampler** | 缓解 cloudy 类 (388张) 数据偏少问题 |
| **TTA** | 8次增强 + 加权平均，提分 1-3% |
| **Macro F1 早停** | 以 Macro F1 为准监控，避免过拟合 |

---

## 📊 比赛数据信息

| 类别 | 训练集 | 备注 |
|------|--------|------|
| ☁️ cloudy | 388 | ⚠️ 最少，使用 WeightedSampler |
| 🌧️ rainy | 727 | 最多 |
| ❄️ snowy | 703 | |
| ☀️ sunny | 605 | |
| **总计** | **2,423** | 80%训练 / 20%验证 |

由于 cloudy 类样本显著偏少，训练时启用 `WeightedRandomSampler` 使其被采样概率约提升 1.5 倍。

---

## ⚙️ 调参指南

1. **先跑 baseline**: `python train.py` 默认配置即可
2. **观察混淆矩阵**: 哪两类常混淆→针对性调整增强参数
3. **尝试不同模型**: ConvNeXt → Swin → EfficientNet
4. **启用集成**: 不同架构的模型做加权投票
5. **TTA 冲分**: 最后阶段开启 TTA 提升 1-3%

---

## 📝 配置文件

所有超参数集中在 `config.py` 中，包括：
- 模型选择 (`MODEL_NAME`)
- 训练参数（学习率、epochs、batch_size）
- 数据增强强度
- 正则化参数（dropout、weight decay、label smoothing）
- TTA 策略
- 早停与模型保存
