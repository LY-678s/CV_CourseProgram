"""extract_features.py — 把图像变成特征向量并缓存到磁盘。

三种后端（--backend）：
  pixels            免 GPU、免 torch：2x2 平均池化后的原始像素（16x16x3=768 维）。
                    用来快速跑通全流程；没有 GPU 时也可作为最弱基线。
  resnet18_imagenet 需要 torch + torchvision：ImageNet 预训练 ResNet-18，
                    把 32x32 放大到 --resize 再提特征（不训练）。
  resnet18_cifar    需要 torch：CIFAR 版 ResNet-18（3x3 stem、无 maxpool），
                    只在 64 个训练类上从零训练 --epochs 轮，然后冻结提取 512 维。

产物（features/ 目录）：
  {backend}_{split}.npy          float32 [N, d]，已 L2 归一化
  {backend}_{split}_labels.npy   int16   [N]，类内编号 0..num_classes-1
  {backend}_meta.json            维度、样本数、类名、checkpoint 路径

用法：
  python3 extract_features.py --backend pixels
  python3 extract_features.py --backend resnet18_cifar --epochs 50 --device cuda
  python3 extract_features.py --backend resnet18_imagenet --resize 224 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROJECT, "data")
SPLITS = os.path.join(PROJECT, "splits")
FEATURES = os.path.join(PROJECT, "features")
CKPT = os.path.join(PROJECT, "checkpoints")


def l2norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return (x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)).astype(np.float32)


def load_split() -> tuple[dict[str, list[str]], dict[str, int]]:
    split = json.load(open(os.path.join(SPLITS, "split.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(DATA, "meta.json"), encoding="utf-8"))
    name2idx = {n: i for i, n in enumerate(meta["class_names"])}
    return split, name2idx


def split_indices(split: dict[str, list[str]], name2idx: dict[str, int]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """每个 split 返回 (图像索引数组, 类内编号数组)。"""
    labels_all = np.load(os.path.join(DATA, "labels.npy"))
    out = {}
    for k, classes in split.items():
        cls_ids = np.array([name2idx[c] for c in classes])
        order_idx = np.argsort(cls_ids)              # searchsorted 要求升序，先排好
        sorted_ids = cls_ids[order_idx]
        mask = np.isin(labels_all, sorted_ids)
        idx = np.flatnonzero(mask)
        pos = np.searchsorted(sorted_ids, labels_all[idx])
        local = order_idx[pos].astype(np.int16)      # 映射回 split 里的类序号
        keep = np.argsort(local, kind="stable")      # 同类样本排在一起，便于排查
        out[k] = (idx[keep], local[keep])
    return out


# ---------------------------------------------------------------------------
# 后端 1：像素特征（无需 torch）
# ---------------------------------------------------------------------------
def features_pixels(images: np.ndarray, idx: np.ndarray) -> np.ndarray:
    x = images[idx].astype(np.float32) / 255.0
    n = x.shape[0]
    x = x.reshape(n, 16, 2, 16, 2, 3).mean(axis=(2, 4)).reshape(n, -1)
    x = x - x.mean(axis=0, keepdims=True)                 # 去中心：少样本里这一步常带来稳定提升
    return l2norm(x)


# ---------------------------------------------------------------------------
# 后端 2/3：ResNet-18（需要 torch）
# ---------------------------------------------------------------------------
def _torch_device(name: str):
    import torch
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_cifar_resnet18(num_classes: int):
    import torch.nn as nn
    from torchvision.models import resnet18
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()                            # 32x32 不做 4 倍下采样
    m.fc = nn.Linear(512, num_classes)
    return m


def _normalize(xb, device):
    import torch
    mean = torch.tensor([0.5071, 0.4866, 0.4409], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.2673, 0.2564, 0.2762], device=device).view(1, 3, 1, 1)
    return (xb - mean) / std


def _augment(xb, device):
    """随机裁剪 + 水平翻转 + 归一化。用 torchvision 的 v2 变换处理整个 batch，
    比逐张 Python 循环快很多（尤其 GPU 上）。"""
    from torchvision.transforms import v2
    aug = v2.Compose([
        v2.RandomCrop(32, padding=4, padding_mode="reflect"),
        v2.RandomHorizontalFlip(),
    ])
    return _normalize(aug(xb), device)


def train_resnet18_cifar(images, train_idx, train_labels, num_classes, epochs, batch, device, ckpt):
    """train_labels 必须是与 train_idx 一一对应的类内编号 0..num_classes-1，
    不能传 CIFAR-100 的全局标签（0..99），否则交叉熵会越界。"""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    train_labels = np.asarray(train_labels)
    if train_labels.min() < 0 or train_labels.max() >= num_classes:
        raise ValueError(
            f"训练标签必须在 0..{num_classes - 1} 之间，收到 {int(train_labels.min())}..{int(train_labels.max())}。"
            "这里要的是 split 内部的类编号（split_indices 的第二列），不是 CIFAR-100 的全局标签。")

    x = torch.from_numpy(images[train_idx].transpose(0, 3, 1, 2).copy()).float().div_(255.0)
    y = torch.from_numpy(train_labels.astype(np.int64))
    batch = max(2, min(batch, len(x)))
    loader = DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=True, num_workers=0,
                        drop_last=len(x) >= batch)

    model = _build_cifar_resnet18(num_classes).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    step = 0
    for ep in range(epochs):
        model.train()
        loss_sum = correct = total = 0
        t0 = time.time()
        for xb, yb in loader:
            xb = _augment(xb.to(device), device)
            yb = yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * yb.numel()
            correct += (out.argmax(1) == yb).sum().item()
            total += yb.numel()
            step += 1
        sched.step()
        print(f"  epoch {ep+1:3d}/{epochs}  loss {loss_sum/total:.3f}  "
              f"train_acc {correct/total*100:5.2f}%  {time.time()-t0:5.1f}s", flush=True)
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    torch.save(model.state_dict(), ckpt)
    print(f"  checkpoint -> {ckpt}")
    return model


def extract_torch(model, images, idx, device, batch=256, resize=None):
    import torch
    import torch.nn.functional as F

    model.eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            sel = idx[i:i + batch]
            xb = torch.from_numpy(images[sel].transpose(0, 3, 1, 2).copy()).float().div_(255.0).to(device)
            if resize:
                xb = F.interpolate(xb, size=(resize, resize), mode="bilinear", align_corners=False)
            xb = _normalize(xb, device)
            feats.append(model(xb).cpu().numpy())
    return np.concatenate(feats).astype(np.float32)


def _strip_fc(model):
    import torch.nn as nn
    model.fc = nn.Identity()
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description="提取并缓存图像特征")
    ap.add_argument("--backend", default="pixels",
                    choices=["pixels", "resnet18_imagenet", "resnet18_cifar"])
    ap.add_argument("--epochs", type=int, default=50, help="resnet18_cifar 的训练轮数")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--resize", type=int, default=224, help="resnet18_imagenet 的输入边长")
    ap.add_argument("--device", default="auto", help="auto / cpu / cuda / cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="每个 split 只用前 N 个样本，便于快速自检")
    ap.add_argument("--suffix", default="", help="给输出文件加后缀，便于同时保留多套特征")
    args = ap.parse_args()

    os.makedirs(FEATURES, exist_ok=True)
    split, name2idx = load_split()
    parts = split_indices(split, name2idx)
    images = np.load(os.path.join(DATA, "images.npy"), mmap_mode="r")
    tag = args.backend + (f"_{args.suffix}" if args.suffix else "")

    if args.limit:
        parts = {k: (i[: args.limit], l[: args.limit]) for k, (i, l) in parts.items()}
        print(f"[提示] --limit {args.limit}：每个 split 只取前 {args.limit} 张，产物不能用于正式实验")

    meta = {"backend": args.backend, "suffix": args.suffix, "dim": None, "splits": {}}

    if args.backend == "pixels":
        for k, (idx, lab) in parts.items():
            f = features_pixels(images, idx)
            np.save(os.path.join(FEATURES, f"{tag}_{k}.npy"), f)
            np.save(os.path.join(FEATURES, f"{tag}_{k}_labels.npy"), lab)
            meta["splits"][k] = {"num": int(len(idx)), "classes": split[k]}
            meta["dim"] = int(f.shape[1])
            print(f"[{k}] {f.shape}  L2 范数均值 {np.linalg.norm(f, axis=1).mean():.4f}")
    else:
        device = _torch_device(args.device)
        print(f"[设备] {device}")
        if args.backend == "resnet18_cifar":
            ckpt = os.path.join(CKPT, f"resnet18_cifar{('_'+args.suffix) if args.suffix else ''}.pt")
            print(f"[训练] 64 个训练类，{args.epochs} 轮")
            train_idx, train_labels = parts["train"]
            model = train_resnet18_cifar(images, train_idx, train_labels,
                                         64, args.epochs, args.batch, device, ckpt)
            meta["checkpoint"] = ckpt
            resize = None
        else:
            from torchvision.models import resnet18, ResNet18_Weights
            model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            meta["checkpoint"] = "torchvision IMAGENET1K_V1"
            resize = args.resize
        model = _strip_fc(model).to(device)

        for k, (idx, lab) in parts.items():
            f = extract_torch(model, images, idx, device, batch=args.batch, resize=resize)
            f = l2norm(f - f.mean(axis=0, keepdims=True))
            np.save(os.path.join(FEATURES, f"{tag}_{k}.npy"), f)
            np.save(os.path.join(FEATURES, f"{tag}_{k}_labels.npy"), lab)
            meta["splits"][k] = {"num": int(len(idx)), "classes": split[k]}
            meta["dim"] = int(f.shape[1])
            print(f"[{k}] {f.shape}  L2 范数均值 {np.linalg.norm(f, axis=1).mean():.4f}")

    meta["num_classes_total"] = 100
    meta["split_source"] = json.load(open(os.path.join(DATA, "meta.json"), encoding="utf-8"))["split_source"]
    json.dump(meta, open(os.path.join(FEATURES, f"{tag}_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"[完成] features/{tag}_*.npy")


if __name__ == "__main__":
    main()
