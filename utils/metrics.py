"""
评估指标计算 — 准确率、Macro F1、每类F1、混淆矩阵
"""
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
)
import matplotlib.pyplot as plt
import seaborn as sns

from config import CLASS_NAMES


def compute_metrics(y_true, y_pred, y_prob=None):
    """
    综合评估指标

    Args:
        y_true: 真实标签列表
        y_pred: 预测标签列表
        y_prob: 预测概率 (可选)，用于计算 AUC

    Returns:
        metrics_dict
    """
    metrics = {}

    # 准确率
    metrics["accuracy"] = accuracy_score(y_true, y_pred)

    # F1-Score (Macro 和 Weighted)
    metrics["f1_macro"] = f1_score(y_true, y_pred, average="macro")
    metrics["f1_weighted"] = f1_score(y_true, y_pred, average="weighted")

    # Precision / Recall (macro)
    metrics["precision_macro"] = precision_score(y_true, y_pred, average="macro", zero_division=0)
    metrics["recall_macro"] = recall_score(y_true, y_pred, average="macro", zero_division=0)

    # 每类 F1
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    for i, cls in enumerate(CLASS_NAMES):
        metrics[f"f1_{cls}"] = per_class_f1[i]

    return metrics


def print_metrics(metrics, title="评估结果"):
    """格式化输出指标"""
    print(f"\n{'='*40}")
    print(f"  {title}")
    print(f"{'='*40}")
    print(f"  Accuracy:      {metrics['accuracy']:.4f}")
    print(f"  F1 (Macro):    {metrics['f1_macro']:.4f}")
    print(f"  F1 (Weighted): {metrics['f1_weighted']:.4f}")
    print(f"  Precision:     {metrics['precision_macro']:.4f}")
    print(f"  Recall:        {metrics['recall_macro']:.4f}")
    print(f"{'─'*40}")
    for cls in CLASS_NAMES:
        print(f"  F1 ({cls}):      {metrics.get(f'f1_{cls}', 0):.4f}")
    print(f"{'='*40}\n")


def plot_confusion_matrix(y_true, y_pred, save_path=None, normalize=True):
    """
    绘制混淆矩阵

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        save_path: 保存路径（None 则显示）
        normalize: 是否归一化为百分比
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        fmt = '.2f'
        vmin, vmax = 0, 1
    else:
        fmt = 'd'
        vmin, vmax = None, None

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt=fmt, cmap='Blues',
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        vmin=vmin, vmax=vmax,
    )
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix' + (' (Normalized)' if normalize else ''))

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Metrics] 混淆矩阵已保存: {save_path}")
    plt.close()


class MetricTracker:
    """
    训练过程中的指标追踪器
    累积 batch 级别数据，epoch 结束时计算总体指标
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.y_true = []
        self.y_pred = []
        self.y_prob = []
        self.losses = []

    def update(self, y_true_batch, y_pred_batch, y_prob_batch=None, loss=None):
        """更新一批数据的预测结果"""
        if isinstance(y_true_batch, torch.Tensor):
            y_true_batch = y_true_batch.cpu().numpy().tolist()
        if isinstance(y_pred_batch, torch.Tensor):
            y_pred_batch = y_pred_batch.cpu().numpy().tolist()
        if y_prob_batch is not None and isinstance(y_prob_batch, torch.Tensor):
            y_prob_batch = y_prob_batch.cpu().numpy()

        self.y_true.extend(y_true_batch)
        self.y_pred.extend(y_pred_batch)
        if y_prob_batch is not None:
            self.y_prob.extend(y_prob_batch)
        if loss is not None:
            self.losses.append(loss)

    @property
    def avg_loss(self):
        return np.mean(self.losses) if self.losses else 0.0

    def get_metrics(self):
        return compute_metrics(self.y_true, self.y_pred)
