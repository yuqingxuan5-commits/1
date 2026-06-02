"""
模型创建与 EMA — 支持 ConvNeXt / Swin / EfficientNet 等
"""
import torch
import torch.nn as nn
import timm

from config import (
    MODEL_NAME, NUM_CLASSES, PRETRAINED,
    DROP_PATH_RATE, DROPOUT_RATE,
)


def create_model(
    model_name=MODEL_NAME,
    num_classes=NUM_CLASSES,
    pretrained=PRETRAINED,
    drop_path_rate=DROP_PATH_RATE,
    dropout_rate=DROPOUT_RATE,
):
    """
    创建预训练模型并替换分类头

    Args:
        model_name: timm 支持的模型名
        num_classes: 分类数
        pretrained: 是否加载 ImageNet 预训练权重
        drop_path_rate: Stochastic Depth 概率
        dropout_rate: 分类头 Dropout

    Returns:
        model, num_features (分类头输入维度)
    """
    print(f"[Model] 创建模型: {model_name}")
    print(f"[Model] 预训练: {pretrained}")

    # timm 支持的 drop_path_rate
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
    )

    # 对于不支持直接替换分类头的模型，手动替换
    if hasattr(model, 'head') and hasattr(model.head, 'in_features'):
        in_features = model.head.in_features
        model.head = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_features, num_classes),
        )
        print(f"[Model] 替换 head: {in_features} → {num_classes}")
    elif hasattr(model, 'classifier') and hasattr(model.classifier, 'in_features'):
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_features, num_classes),
        )
        print(f"[Model] 替换 classifier: {in_features} → {num_classes}")
    else:
        # 尝试自动获取分类器维度
        in_features = model.num_features
        print(f"[Model] num_features = {in_features}, 请手动检查分类头")

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] 总参数: {total_params/1e6:.2f}M")
    print(f"[Model] 可训练参数: {trainable_params/1e6:.2f}M")

    return model


def freeze_backbone(model, unfreeze_ratio=0.0):
    """
    冻结 backbone 层

    Args:
        model: PyTorch 模型
        unfreeze_ratio: 0.0=全部冻结, 1.0=全部解冻
                       0.3=解冻最后30%的层

    返回: (model, 可训练参数数量)
    """
    # 获取所有层（排除分类头）
    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if 'head' in name or 'classifier' in name or 'fc' in name:
            head_params.append(param)
        else:
            backbone_params.append((name, param))

    n_layers = len(backbone_params)
    unfreeze_start = int(n_layers * (1 - unfreeze_ratio))

    for i, (name, param) in enumerate(backbone_params):
        param.requires_grad = (i >= unfreeze_start)

    for param in head_params:
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Freeze] 冻结 backbone 前 {unfreeze_start}/{n_layers} 层")
    print(f"[Freeze] 可训练参数: {trainable/1e6:.2f}M")

    return model


def get_layerwise_lr_groups(model, backbone_lr=5e-5, head_lr=2e-4, weight_decay=0.05):
    """
    差异化学习率 —— 底层用低LR，高层用高LR

    返回 param_groups 列表，直接传给 optimizer
    """
    decay_params = []
    no_decay_params = []
    head_decay_params = []
    head_no_decay_params = []

    # 层编号 + 阶段分组
    named_layers = list(model.named_parameters())
    total_backbone = sum(1 for n, p in named_layers
                         if 'head' not in n and 'classifier' not in n)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_head = any(k in name for k in ['head', 'classifier', 'fc'])
        is_decay = 'bias' not in name and 'norm' not in name and 'bn' not in name

        # 计算层级系数：底层 0.1x ~ 高层 1.0x
        if is_head:
            lr_scale = 1.0
        else:
            # 基于参数名的位置估算层级
            if 'stem' in name or 'patch_embed' in name:
                lr_scale = 0.1
            elif 'stages.0' in name or 'layers.0' in name or 'blocks.0' in name:
                lr_scale = 0.3
            elif 'stages.1' in name or 'layers.1' in name or 'blocks.1' in name:
                lr_scale = 0.5
            elif 'stages.2' in name or 'layers.2' in name or 'blocks.2' in name:
                lr_scale = 0.8
            else:
                lr_scale = 1.0

        if is_head:
            group_lr = head_lr * lr_scale
            if is_decay:
                head_decay_params.append(param)
            else:
                head_no_decay_params.append(param)
        else:
            group_lr = backbone_lr * lr_scale
            if is_decay:
                decay_params.append({'params': param, 'lr': group_lr, 'weight_decay': weight_decay})
            else:
                no_decay_params.append({'params': param, 'lr': group_lr, 'weight_decay': 0.0})

    # 添加 head 参数
    if head_decay_params:
        decay_params.append({'params': head_decay_params, 'lr': head_lr, 'weight_decay': weight_decay})
    if head_no_decay_params:
        no_decay_params.append({'params': head_no_decay_params, 'lr': head_lr, 'weight_decay': 0.0})

    return decay_params + no_decay_params


class ModelEmaV2(nn.Module):
    """
    Exponential Moving Average of model parameters (timm 风格)
    用于提高验证/测试精度
    """
    def __init__(self, model, decay=0.999):
        super().__init__()
        self.decay = decay
        self.model = model
        self.shadow = {}
        self.backup = {}

    def register(self):
        """注册模型参数到 EMA"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        """每个 training step 后调用: 更新 EMA"""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    assert name in self.shadow
                    new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                    self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        """将 EMA 参数应用到模型（验证/测试前调用）"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]

    def restore(self):
        """恢复原始参数（验证完后调用）"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}

    def to(self, device):
        self.shadow = {k: v.to(device) for k, v in self.shadow.items()}
        return self


class CenterLoss(nn.Module):
    """
    Center Loss — 增加类内紧凑度
    Wen et al. "A Discriminative Feature Learning Approach for Deep Face Recognition" 2016
    """
    def __init__(self, num_classes, feat_dim, use_cuda=True):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.use_cuda = use_cuda

        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))
        nn.init.xavier_uniform_(self.centers)

    def forward(self, x, labels):
        """
        Args:
            x: feature vector (batch_size, feat_dim)
            labels: ground truth labels (batch_size,)
        """
        batch_size = x.size(0)
        distmat = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(batch_size, self.num_classes) + \
                  torch.pow(self.centers, 2).sum(dim=1, keepdim=True).expand(self.num_classes, batch_size).t()
        distmat.addmm_(x, self.centers.t(), beta=1, alpha=-2)

        classes = torch.arange(self.num_classes).long()
        if self.use_cuda:
            classes = classes.cuda()
        labels = labels.unsqueeze(1).expand(batch_size, self.num_classes)
        mask = labels.eq(classes.expand(batch_size, self.num_classes))

        dist = distmat * mask.float()
        loss = dist.clamp(min=1e-12, max=1e+12).sum() / batch_size

        return loss
