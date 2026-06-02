"""
日志工具 — TensorBoard + 终端日志
"""
import os
import sys
import logging
from datetime import datetime

from torch.utils.tensorboard import SummaryWriter

from config import LOG_DIR


class Logger:
    """
    统一日志管理：TensorBoard + 文件日志 + 终端输出
    """
    def __init__(self, experiment_name=None):
        if experiment_name is None:
            experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.log_dir = LOG_DIR / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard
        self.writer = SummaryWriter(log_dir=str(self.log_dir))

        # 文件日志
        self._setup_file_logger(experiment_name)

        print(f"[Logger] TensorBoard 日志: {self.log_dir}")
        print(f"[Logger] 启动命令: tensorboard --logdir={self.log_dir}")

    def _setup_file_logger(self, experiment_name):
        log_file = self.log_dir / f"{experiment_name}.log"

        self.file_logger = logging.getLogger(experiment_name)
        self.file_logger.setLevel(logging.INFO)
        self.file_logger.handlers.clear()

        # 文件 handler
        fh = logging.FileHandler(str(log_file), encoding='utf-8')
        fh.setLevel(logging.INFO)
        fh.setFormatter(logging.Formatter(
            '%(asctime)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S'
        ))
        self.file_logger.addHandler(fh)

    def log_metrics(self, metrics, step, prefix="train"):
        """记录指标到 TensorBoard 和文件"""
        for key, value in metrics.items():
            self.writer.add_scalar(f"{prefix}/{key}", value, step)
            self.file_logger.info(f"{prefix}/{key}: {value:.4f}")

    def log_histogram(self, name, values, step):
        """记录权重直方图"""
        self.writer.add_histogram(name, values, step)

    def log_image(self, name, img_tensor, step):
        """记录图片"""
        self.writer.add_image(name, img_tensor, step)

    def log_lr(self, lr, step):
        """记录学习率"""
        self.writer.add_scalar("train/lr", lr, step)

    def close(self):
        self.writer.close()
        for handler in self.file_logger.handlers:
            handler.close()
            self.file_logger.removeHandler(handler)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
