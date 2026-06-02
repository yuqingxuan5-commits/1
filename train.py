"""
天气图像分类 — 主训练脚本
支持：分阶段微调、EMA、MixUp/CutMix、TensorBoard 监控、早停
"""
import os
import sys
import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import numpy as np

# 将项目根目录加入 import 路径
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg
from data import create_dataloaders, get_class_weights
from data.transforms import pil_to_numpy, get_train_transform, get_mixed_transform
from models import create_model, ModelEmaV2, CenterLoss
from models.model import get_layerwise_lr_groups, freeze_backbone
from utils import MetricTracker, compute_metrics, print_metrics, plot_confusion_matrix
from utils.logger import Logger

warnings.filterwarnings("ignore", category=UserWarning)


def set_seed(seed=cfg.SEED):
    """全局随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def mixup_data(x, y, alpha=cfg.MIXUP_ALPHA):
    """MixUp 数据增强"""
    if alpha > 0.0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """MixUp 损失 = lam * CE(pred, y_a) + (1-lam) * CE(pred, y_b)"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_one_epoch(
    model, loader, criterion, optimizer, scheduler,
    device, epoch, scaler, logger, ema_model=None,
    use_mixup=False, center_criterion=None, center_weight=0.0,
):
    """
    训练一个 epoch
    """
    model.train()
    tracker = MetricTracker()

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        # MixUp
        if use_mixup and np.random.random() < cfg.MIXUP_PROB:
            images, labels_a, labels_b, lam = mixup_data(images, labels)
        else:
            use_mixup_here = False

        optimizer.zero_grad()

        with autocast():
            outputs = model(images)

            if use_mixup and np.random.random() < cfg.MIXUP_PROB:
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                loss = criterion(outputs, labels)

            # Center Loss（如果启用）
            if center_criterion is not None:
                # 需要模型返回 feature vector，这里简化为二次前传
                pass

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()

        # EMA 更新
        if ema_model is not None:
            ema_model.update()

        # 统计
        probs = torch.softmax(outputs.detach(), dim=1)
        preds = probs.argmax(dim=1)
        tracker.update(
            labels.cpu(), preds.cpu(),
            y_prob_batch=probs.cpu(), loss=loss.item(),
        )

        # 进度打印
        if (batch_idx + 1) % max(1, len(loader) // 5) == 0:
            metrics = tracker.get_metrics()
            print(f"  [Train] Epoch {epoch} | Batch {batch_idx+1}/{len(loader)} "
                  f"| Loss: {tracker.avg_loss:.4f} | Acc: {metrics['accuracy']:.4f}")

    # 整个 epoch 的指标
    epoch_metrics = tracker.get_metrics()
    epoch_metrics["loss"] = tracker.avg_loss

    return epoch_metrics


@torch.no_grad()
def validate(model, loader, criterion, device, epoch, logger):
    """验证集评估"""
    model.eval()
    tracker = MetricTracker()

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        with autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)

        probs = torch.softmax(outputs, dim=1)
        preds = probs.argmax(dim=1)
        tracker.update(
            labels.cpu(), preds.cpu(),
            y_prob_batch=probs.cpu(), loss=loss.item(),
        )

    # 计算指标
    val_metrics = tracker.get_metrics()
    val_metrics["loss"] = tracker.avg_loss

    print(f"\n[Val] Epoch {epoch} — Loss: {val_metrics['loss']:.4f} "
          f"| Acc: {val_metrics['accuracy']:.4f} "
          f"| F1 (Macro): {val_metrics['f1_macro']:.4f}")
    for cls in cfg.CLASS_NAMES:
        print(f"      F1 ({cls}): {val_metrics.get(f'f1_{cls}', 0):.4f}")

    return val_metrics


def train(config_override=None):
    """
    完整训练流程

    Args:
        config_override: 可覆盖 config.py 中的参数（dict）
    """
    # 参数覆盖
    if config_override:
        for k, v in config_override.items():
            setattr(cfg, k, v)

    # 设置随机种子
    set_seed(cfg.SEED)
    device = torch.device(cfg.DEVICE)
    print(f"\n{'#'*50}")
    print(f"  天气图像分类训练")
    print(f"  设备: {device}")
    print(f"  模型: {cfg.MODEL_NAME}")
    print(f"  图片大小: {cfg.IMG_SIZE}")
    print(f"{'#'*50}\n")

    # ===== 1. 数据加载 =====
    print("[1/5] 加载数据...")
    train_loader, val_loader = create_dataloaders(
        use_weighted_sampler=True,  # 缓解 cloudy 数据偏少
    )

    # ===== 2. 模型创建 =====
    print("\n[2/5] 创建模型...")
    model = create_model(
        model_name=cfg.MODEL_NAME,
        pretrained=cfg.PRETRAINED,
    )
    model.to(device)

    # EMA
    ema_model = ModelEmaV2(model, decay=cfg.EMA_DECAY)
    ema_model.register()
    ema_model.to(device)

    # ===== 3. 损失函数与优化器 =====
    print("\n[3/5] 配置损失与优化器...")

    # 主损失函数
    class_weights = get_class_weights().to(device)
    criterion = nn.CrossEntropyLoss(
        label_smoothing=cfg.LABEL_SMOOTHING,
    )

    # Center Loss（可选，需要修改模型返回特征）
    center_criterion = None
    center_weight = cfg.CENTER_LOSS_WEIGHT if cfg.USE_CENTER_LOSS else 0.0

    # 优化器 — 差异化学习率
    param_groups = get_layerwise_lr_groups(
        model,
        backbone_lr=cfg.BASE_LR,
        head_lr=cfg.HEAD_LR,
        weight_decay=cfg.WEIGHT_DECAY,
    )
    optimizer = optim.AdamW(param_groups, betas=cfg.BETAS)

    # 调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=cfg.T_0,
        T_mult=cfg.T_MULT,
        eta_min=cfg.ETA_MIN,
    )

    # Warmup 调度器
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        total_iters=cfg.WARMUP_EPOCHS,
    )
    # 组合调度器：先 warmup，再 cosine
    main_scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, scheduler],
        milestones=[cfg.WARMUP_EPOCHS],
    )

    # 混合精度
    scaler = GradScaler()

    # ===== 4. 日志系统 =====
    print("\n[4/5] 初始化日志...")
    logger = Logger(experiment_name=f"{cfg.MODEL_NAME}_{datetime.now().strftime('%m%d_%H%M')}")

    # 保存配置
    config_dict = {k: getattr(cfg, k) for k in dir(cfg)
                   if not k.startswith('_') and not hasattr(getattr(cfg, k), '__call__')}
    with open(logger.log_dir / "config.json", "w") as f:
        json.dump(config_dict, f, indent=2, default=str)

    # ===== 5. 训练循环 =====
    print("\n[5/5] 开始训练...")
    print(f"  Total epochs: {cfg.NUM_EPOCHS}")
    print(f"  Warmup: {cfg.WARMUP_EPOCHS} epochs")
    print(f"  Freeze head-only: {cfg.FREEZE_EPOCHS} epochs\n")

    best_f1 = 0.0
    best_epoch = 0
    early_stop_counter = 0
    train_metrics_history = []
    val_metrics_history = []

    for epoch in range(1, cfg.NUM_EPOCHS + 1):
        print(f"\n{'─'*50}")
        print(f"  Epoch {epoch}/{cfg.NUM_EPOCHS}")
        print(f"{'─'*50}")

        # ===== 分阶段微调策略 =====
        if epoch == 1:
            print("[Phase 1] 冻结 backbone，仅训练 head")
            freeze_backbone(model, unfreeze_ratio=0.0)
            # 重新设置优化器参数组（仅 head）
            head_params = [p for n, p in model.named_parameters()
                           if p.requires_grad and ('head' in n or 'classifier' in n)]
            optimizer = optim.AdamW(
                [{'params': head_params, 'lr': cfg.HEAD_LR, 'weight_decay': cfg.WEIGHT_DECAY}],
            )
            scaler = GradScaler()

        elif epoch == cfg.FREEZE_EPOCHS + 1:
            print(f"[Phase 2] 解冻 backbone 后 2/3 层，LR={cfg.BASE_LR}")
            freeze_backbone(model, unfreeze_ratio=0.3)
            param_groups = get_layerwise_lr_groups(
                model, backbone_lr=cfg.BASE_LR, head_lr=cfg.HEAD_LR,
            )
            optimizer = optim.AdamW(param_groups, betas=cfg.BETAS)
            scaler = GradScaler()

        elif epoch == cfg.FREEZE_EPOCHS + cfg.UNFREEZE_EPOCHS + 1:
            print(f"[Phase 3] 解冻全部层，精细微调 LR={cfg.BASE_LR*0.5}")
            freeze_backbone(model, unfreeze_ratio=1.0)
            param_groups = get_layerwise_lr_groups(
                model,
                backbone_lr=cfg.BASE_LR * 0.5,
                head_lr=cfg.HEAD_LR * 0.5,
            )
            optimizer = optim.AdamW(param_groups, betas=cfg.BETAS)
            scaler = GradScaler()

        # ===== 训练 =====
        use_mixup = epoch > cfg.WARMUP_EPOCHS  # warmup 阶段不使用 MixUp
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, main_scheduler,
            device, epoch, scaler, logger, ema_model=ema_model,
            use_mixup=use_mixup,
            center_criterion=center_criterion,
            center_weight=center_weight,
        )

        # ===== 评估（用 EMA 模型） =====
        ema_model.apply_shadow()
        val_metrics = validate(model, val_loader, criterion, device, epoch, logger)
        ema_model.restore()

        # 记录
        logger.log_metrics(train_metrics, epoch, prefix="train")
        logger.log_metrics(val_metrics, epoch, prefix="val")

        # 学习率
        current_lr = optimizer.param_groups[0]['lr']
        logger.log_lr(current_lr, epoch)

        train_metrics_history.append(train_metrics)
        val_metrics_history.append(val_metrics)

        # ===== 调度器步进 =====
        main_scheduler.step()

        # ===== 早停 + 保存最佳模型 =====
        current_f1 = val_metrics.get("f1_macro", 0)
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_epoch = epoch

            # 保存 best model
            ema_model.apply_shadow()
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_metrics': val_metrics,
                'val_f1_macro': val_metrics.get('f1_macro'),
            }
            torch.save(checkpoint, cfg.BEST_CHECKPOINT)
            ema_model.restore()

            print(f"\n  [BEST] 新最佳模型! F1 (Macro): {best_f1:.4f} (epoch {epoch})")
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            print(f"  早停计数器: {early_stop_counter}/{cfg.EARLY_STOP_PATIENCE}")

        if early_stop_counter >= cfg.EARLY_STOP_PATIENCE:
            print(f"\n  [STOP] 早停触发! 最佳 epoch: {best_epoch}, F1: {best_f1:.4f}")
            break

    # ===== 训练结束 =====
    print(f"\n{'='*50}")
    print(f"  训练完成!")
    print(f"  最佳 Epoch: {best_epoch}")
    print(f"  最佳 F1 (Macro): {best_f1:.4f}")
    print(f"  模型已保存: {cfg.BEST_CHECKPOINT}")
    print(f"{'='*50}")

    # 在验证集上评估最佳模型 + 混淆矩阵
    print("\n[Final] 在验证集上评估最佳模型...")
    checkpoint = torch.load(cfg.BEST_CHECKPOINT, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    ema_model.apply_shadow()

    # 手动收集 y_true / y_pred 用于混淆矩阵
    model.eval()
    all_true, all_pred = [], []
    for images, labels in val_loader:
        images = images.to(device)
        with torch.no_grad(), autocast():
            outputs = model(images)
            preds = outputs.argmax(dim=1)
        all_true.extend(labels.cpu().numpy().tolist())
        all_pred.extend(preds.cpu().numpy().tolist())

    final_metrics = validate(model, val_loader, criterion, device, epoch, logger)
    ema_model.restore()

    print_metrics(final_metrics, title="最终验证集结果")

    # 混淆矩阵
    plot_confusion_matrix(
        all_true, all_pred,
        save_path=str(logger.log_dir / "confusion_matrix.png"),
    )

    logger.close()

    return best_f1, best_epoch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="天气图像分类训练")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=None, help="批大小")
    parser.add_argument("--img_size", type=int, default=None, help="图片尺寸")
    parser.add_argument("--no_pretrained", action="store_true", help="不使用预训练权重（测试用）")
    parser.add_argument("--lr", type=float, default=None, help="backbone学习率")
    parser.add_argument("--head_lr", type=float, default=None, help="head学习率")
    parser.add_argument("--model", type=str, default=None, help="模型名称")
    args = parser.parse_args()

    # 命令行参数覆盖
    overrides = {}
    if args.model: overrides["MODEL_NAME"] = args.model
    if args.epochs: overrides["NUM_EPOCHS"] = args.epochs
    if args.batch_size: overrides["BATCH_SIZE"] = args.batch_size
    if args.img_size: overrides["IMG_SIZE"] = args.img_size
    if args.lr: overrides["BASE_LR"] = args.lr
    if args.head_lr: overrides["HEAD_LR"] = args.head_lr
    if args.no_pretrained: overrides["PRETRAINED"] = False

    train(config_override=overrides if overrides else None)
