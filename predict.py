"""
天气图像分类 — 推理脚本
功能：单张图片预测 / 批量预测 / TTA
"""
import sys
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg
from models import create_model
from data.transforms import (
    get_val_transform, get_tta_transform,
    pil_to_numpy, apply_transform, apply_tta_batch,
)


def load_model(checkpoint_path=None, device=None):
    """
    加载训练好的模型

    Args:
        checkpoint_path: 模型权重路径，默认 cfg.BEST_CHECKPOINT
        device: 推理设备

    Returns:
        model, device
    """
    if device is None:
        device = torch.device(cfg.DEVICE)
    if checkpoint_path is None:
        checkpoint_path = cfg.BEST_CHECKPOINT

    print(f"[Predict] 加载模型: {cfg.MODEL_NAME}")
    print(f"[Predict] 权重: {checkpoint_path}")

    model = create_model()
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # 兼容不同 key 命名
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()

    print(f"[Predict] 模型加载完成!")

    # 如果有验证指标，打印
    if 'val_metrics' in checkpoint:
        print(f"[Predict] 保存时验证指标: "
              f"Acc={checkpoint['val_metrics'].get('accuracy', 'N/A'):.4f}, "
              f"F1={checkpoint['val_metrics'].get('f1_macro', 'N/A'):.4f}")

    return model, device


@torch.no_grad()
def predict_single(model, image, device, use_tta=False, n_aug=cfg.TTA_N_AUG):
    """
    预测单张图片

    Args:
        model: 模型
        image: PIL Image 或 numpy array
        device: 设备
        use_tta: 是否使用 TTA
        n_aug: TTA 增强次数

    Returns:
        pred_class: 预测类别名称
        probs: 各类别概率
        conf: 置信度
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    elif not isinstance(image, Image.Image):
        image = Image.open(image).convert("RGB")

    model.eval()

    if use_tta:
        probs = apply_tta_batch(model, image, device, n_aug=n_aug)
    else:
        tensor = apply_transform(get_val_transform(), image).unsqueeze(0).to(device)
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)

    pred_id = probs.argmax().item()
    confidence = probs[pred_id].item()
    pred_class = cfg.CLASS_NAMES[pred_id]

    return pred_class, probs.cpu().numpy(), confidence


@torch.no_grad()
def predict_batch(model, image_paths, device, use_tta=False, batch_size=32):
    """
    批量预测

    Args:
        model: 模型
        image_paths: 图片路径列表
        device: 设备
        use_tta: 是否使用 TTA
        batch_size: 批大小

    Returns:
        results: [{'path': str, 'pred': str, 'conf': float, 'probs': dict}]
    """
    model.eval()
    results = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]
        batch_probs = []

        for img_path in batch_paths:
            image = Image.open(img_path).convert("RGB")

            if use_tta:
                probs = apply_tta_batch(model, image, device)
            else:
                tensor = apply_transform(get_val_transform(), image).unsqueeze(0).to(device)
                logits = model(tensor)
                probs = F.softmax(logits, dim=1).squeeze(0)

            batch_probs.append(probs.cpu().numpy())

        for path_idx, img_path in enumerate(batch_paths):
            probs = batch_probs[path_idx]
            pred_id = probs.argmax()
            prob_dict = {cfg.CLASS_NAMES[j]: float(probs[j]) for j in range(len(cfg.CLASS_NAMES))}

            results.append({
                "path": str(img_path),
                "pred": cfg.CLASS_NAMES[pred_id],
                "conf": float(probs[pred_id]),
                "probs": prob_dict,
            })

        # 进度
        print(f"[Predict] {min(i+batch_size, len(image_paths))}/{len(image_paths)}")

    return results


def predict_from_dir(model, img_dir, device, use_tta=False, extensions=None):
    """
    预测目录下所有图片
    """
    if extensions is None:
        extensions = {'.jpg', '.jpeg', '.png', '.bmp'}

    img_dir = Path(img_dir)
    image_paths = [
        str(p) for p in img_dir.iterdir()
        if p.suffix.lower() in extensions
    ]

    if not image_paths:
        print(f"[Predict] 目录下没有图片: {img_dir}")
        return []

    print(f"[Predict] 找到 {len(image_paths)} 张图片")
    results = predict_batch(model, image_paths, device, use_tta=use_tta)
    return results


def main():
    parser = argparse.ArgumentParser(description="天气分类推理")
    parser.add_argument("--checkpoint", type=str, default=None, help="模型权重路径")
    parser.add_argument("--input", type=str, required=True,
                        help="输入：单张图片路径 或 目录路径")
    parser.add_argument("--tta", action="store_true", help="启用测试时增强")
    parser.add_argument("--tta_n", type=int, default=cfg.TTA_N_AUG, help="TTA次数")
    parser.add_argument("--output", type=str, default=None, help="输出 JSON 文件路径")
    parser.add_argument("--display", action="store_true", help="终端显示预测结果")
    args = parser.parse_args()

    # 加载模型
    model, device = load_model(args.checkpoint)

    input_path = Path(args.input)

    if input_path.is_file():
        # 单张图片预测
        pred_class, probs, conf = predict_single(
            model, input_path, device,
            use_tta=args.tta, n_aug=args.tta_n,
        )
        result = {
            "path": str(input_path),
            "pred": pred_class,
            "conf": conf,
            "probs": {cfg.CLASS_NAMES[i]: float(probs[i]) for i in range(len(cfg.CLASS_NAMES))},
        }
        print(f"\n{'='*50}")
        print(f"  预测结果: {pred_class}")
        print(f"  置信度: {conf:.4f}")
        print(f"{'─'*50}")
        for cls in cfg.CLASS_NAMES:
            bar = '█' * int(probs[cfg.CLASS_NAMES.index(cls)] * 30)
            print(f"  {cls:8s}: {probs[cfg.CLASS_NAMES.index(cls)]:.4f} {bar}")
        print(f"{'='*50}\n")

        results = [result]

    elif input_path.is_dir():
        # 批量预测
        results = predict_from_dir(
            model, input_path, device, use_tta=args.tta,
        )

        # 统计分布
        from collections import Counter
        pred_counts = Counter(r["pred"] for r in results)
        print(f"\n{'='*40}")
        print(f"  预测分布 ({len(results)} 张)")
        print(f"{'─'*40}")
        for cls in cfg.CLASS_NAMES:
            count = pred_counts.get(cls, 0)
            pct = count / len(results) * 100
            bar = '█' * int(pct / 2)
            print(f"  {cls:8s}: {count:4d} ({pct:.1f}%) {bar}")

        if args.display:
            print(f"\n{'─'*40}")
            for r in results:
                print(f"  {Path(r['path']).name:20s} → {r['pred']:8s} (conf={r['conf']:.3f})")
        print(f"{'='*40}\n")
    else:
        print(f"[Error] 输入路径不存在: {args.input}")
        sys.exit(1)

    # 保存结果
    if args.output:
        # 移除 numpy 类型
        serializable_results = []
        for r in results:
            serializable_results.append({
                "path": r["path"],
                "pred": r["pred"],
                "conf": r["conf"],
                "probs": {k: float(v) for k, v in r["probs"].items()},
            })
        with open(args.output, "w") as f:
            json.dump(serializable_results, f, indent=2)
        print(f"[Predict] 结果已保存: {args.output}")


if __name__ == "__main__":
    main()
