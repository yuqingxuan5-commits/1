"""
模型集成 — 多模型加权投票
支持：
  1. 同模型不同 Fold 集成（Bagging）
  2. 不同架构集成（Stacking-like weighted average）
  3. TTA 融合
"""
import sys
import argparse
import json
from pathlib import Path
from collections import Counter

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg
from models import create_model
from data.transforms import get_val_transform, pil_to_numpy, apply_transform


def load_model_for_ensemble(model_name, checkpoint_path, device):
    """加载指定配置的模型"""
    print(f"  加载模型: {model_name}")
    print(f"    权重路径: {checkpoint_path}")

    model = create_model(model_name=model_name)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    elif 'ema_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['ema_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def ensemble_predict(models_and_weights, image, device, use_tta=False):
    """
    模型集成预测

    Args:
        models_and_weights: [(model, weight, model_name), ...]
        image: PIL Image
        device: 设备
        use_tta: 是否对每个模型使用 TTA

    Returns:
        pred_class, probs (加权平均概率)
        ensemble_details: 各模型预测详情
    """
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    elif not isinstance(image, Image.Image):
        image = Image.open(image).convert("RGB")

    # 基础变换
    base_transform = get_val_transform()
    tensor = apply_transform(base_transform, image).unsqueeze(0).to(device)

    total_weight = sum(w for _, w, _ in models_and_weights)
    ensemble_probs = None
    details = []

    for model, weight, model_name in models_and_weights:
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy().squeeze(0)

        if ensemble_probs is None:
            ensemble_probs = np.zeros_like(probs)
        ensemble_probs += (weight / total_weight) * probs

        pred_id = probs.argmax()
        details.append({
            "model": model_name,
            "pred": cfg.CLASS_NAMES[pred_id],
            "conf": float(probs[pred_id]),
            "probs": {cfg.CLASS_NAMES[i]: float(probs[i]) for i in range(len(cfg.CLASS_NAMES))},
        })

    final_pred = cfg.CLASS_NAMES[ensemble_probs.argmax()]
    final_conf = float(ensemble_probs.max())

    return final_pred, ensemble_probs, final_conf, details


def ensemble_predict_batch(models_and_weights, image_paths, device, use_tta=False):
    """批量集成预测"""
    results = []

    for i, img_path in enumerate(image_paths):
        pred, probs, conf, details = ensemble_predict(
            models_and_weights, img_path, device, use_tta=use_tta,
        )
        results.append({
            "path": str(img_path),
            "pred": pred,
            "conf": conf,
            "probs": {cfg.CLASS_NAMES[j]: float(probs[j]) for j in range(len(cfg.CLASS_NAMES))},
            "details": details,
        })

        if (i + 1) % 20 == 0:
            print(f"  [Ensemble] {i+1}/{len(image_paths)}")

    return results


def main():
    parser = argparse.ArgumentParser(description="模型集成推理")
    parser.add_argument("--input", type=str, required=True,
                        help="输入目录（含图片）")
    parser.add_argument("--output", type=str, default=None,
                        help="输出 JSON 路径")
    parser.add_argument("--configs", type=str, nargs="+",
                        help="模型配置: model_name=checkpoint_path=weight")
    args = parser.parse_args()

    device = torch.device(cfg.DEVICE)
    input_path = Path(args.input)

    # 收集图片
    image_paths = [
        str(p) for p in input_path.iterdir()
        if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}
    ]
    if not image_paths:
        print(f"[Error] 无图片: {args.input}")
        return

    print(f"[Ensemble] 找到 {len(image_paths)} 张图片")
    print(f"[Ensemble] 使用 {len(args.configs)} 个模型\n")

    # 加载所有模型
    models_and_weights = []
    for config_str in args.configs:
        parts = config_str.split("=")
        if len(parts) != 3:
            print(f"  ❌ 格式错误: {config_str} (正确格式: name=path=weight)")
            continue
        model_name, ckpt_path, weight = parts
        model = load_model_for_ensemble(model_name, ckpt_path, device)
        models_and_weights.append((model, float(weight), model_name))

    if not models_and_weights:
        print("[Error] 没有成功加载的模型")
        return

    # 执行集成预测
    print(f"\n[Ensemble] 开始集成推理...")
    results = ensemble_predict_batch(models_and_weights, image_paths, device)

    # 统计
    pred_counts = Counter(r["pred"] for r in results)
    print(f"\n{'='*40}")
    print(f"  集成预测分布 ({len(results)} 张)")
    print(f"{'─'*40}")
    for cls in cfg.CLASS_NAMES:
        count = pred_counts.get(cls, 0)
        print(f"  {cls:8s}: {count:4d} ({count/len(results)*100:.1f}%)")

    # 输出
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n[Ensemble] 结果已保存: {args.output}")
    else:
        print(f"\n{'─'*40}")
        for r in results:
            print(f"  {Path(r['path']).name:20s} → {r['pred']:8s} (conf={r['conf']:.3f})")
        print(f"{'='*40}\n")


if __name__ == "__main__":
    main()
