"""prepare_data.py — 下载 CIFAR-100 并构建 CIFAR-FS 的类划分与图像缓存。

只依赖 numpy 和标准库，不需要 torch。产出：
    data/images.npy    uint8  (60000, 32, 32, 3)
    data/labels.npy    int16  (60000,)
    data/meta.json     类名、划分种子、每个 split 的类数与样本数
    splits/split.json  {"train": [64 个类名], "val": [...], "test": [...]}

用法：
    python3 prepare_data.py                    # 用固定种子生成划分（默认）
    python3 prepare_data.py --seed 2026        # 换种子
    python3 prepare_data.py --official-split path/to/split.json   # 用已有划分文件

划分文件格式：{"train": [...], "val": [...], "test": [...]}，值是 CIFAR-100 的类名。
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import tarfile
import urllib.request

import numpy as np

URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # code/ 的上一层
DATA = os.path.join(PROJECT, "data")
SPLITS = os.path.join(PROJECT, "splits")


def download(url: str, dst: str) -> None:
    if os.path.exists(dst) and os.path.getsize(dst) > 100_000_000:
        print(f"[跳过] 已存在 {dst}")
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"[下载] {url}")
    tmp = dst + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                pct = done * 100 / total
                sys.stderr.write(f"\r  {done/1e6:6.1f} / {total/1e6:.1f} MB  {pct:5.1f}%")
                sys.stderr.flush()
    sys.stderr.write("\n")
    os.replace(tmp, dst)


def _load_pickle(tar_path: str, member: str) -> dict:
    with tarfile.open(tar_path, "r:gz") as tf:
        f = tf.extractfile(member)
        if f is None:
            raise RuntimeError(f"压缩包里没有 {member}")
        return pickle.load(f, encoding="bytes")


def load_cifar100() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """返回 (图像 uint8 [60000,32,32,3], 细类标签 int16, 100 个类名)。

    CIFAR-100 官方把每类拆成训练 500 张 + 测试 100 张，这里合成 600 张/类。
    """
    tar_path = os.path.join(DATA, "cifar-100-python.tar.gz")
    download(URL, tar_path)

    train = _load_pickle(tar_path, "cifar-100-python/train")
    test = _load_pickle(tar_path, "cifar-100-python/test")
    meta = _load_pickle(tar_path, "cifar-100-python/meta")

    x = np.concatenate([train[b"data"], test[b"data"]], axis=0)
    y = np.concatenate([train[b"fine_labels"], test[b"fine_labels"]], axis=0).astype(np.int16)
    x = x.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)          # NCHW -> NHWC
    names = [n.decode("utf-8") if isinstance(n, bytes) else n for n in meta[b"fine_label_names"]]
    return np.ascontiguousarray(x), y, names


def build_split(names: list[str], seed: int) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(names))
    return {
        "train": [names[i] for i in perm[:64]],
        "val": [names[i] for i in perm[64:80]],
        "test": [names[i] for i in perm[80:]],
    }


def check_split(split: dict[str, list[str]], names: list[str]) -> None:
    all_classes = split["train"] + split["val"] + split["test"]
    assert len(all_classes) == len(set(all_classes)) == 100, "划分必须覆盖 100 个类且不重复"
    missing = set(all_classes) - set(names)
    assert not missing, f"划分里出现 CIFAR-100 没有的类名: {missing}"
    assert [len(split[k]) for k in ("train", "val", "test")] == [64, 16, 20], "类数必须是 64/16/20"


def main() -> None:
    ap = argparse.ArgumentParser(description="准备 CIFAR-100 与 CIFAR-FS 划分")
    ap.add_argument("--seed", type=int, default=2026, help="生成划分的随机种子")
    ap.add_argument("--official-split", type=str, default=None,
                    help="已有划分文件的路径；给了就不再随机生成")
    args = ap.parse_args()

    os.makedirs(DATA, exist_ok=True)
    os.makedirs(SPLITS, exist_ok=True)

    x, y, names = load_cifar100()
    print(f"[数据] 图像 {x.shape}  标签 {y.shape}  类别 {len(names)}")
    counts = np.bincount(y, minlength=100)
    assert counts.min() == counts.max() == 600, f"每类应为 600 张，实际 {counts.min()}~{counts.max()}"

    if args.official_split:
        split = json.load(open(args.official_split, encoding="utf-8"))
        source = os.path.abspath(args.official_split)
    else:
        split = build_split(names, args.seed)
        source = f"random_seed={args.seed}"
    check_split(split, names)

    np.save(os.path.join(DATA, "images.npy"), x)
    np.save(os.path.join(DATA, "labels.npy"), y)
    json.dump(split, open(os.path.join(SPLITS, "split.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    name2idx = {n: i for i, n in enumerate(names)}
    stats = {}
    for k, cls in split.items():
        idx = [name2idx[c] for c in cls]
        stats[k] = {"num_classes": len(cls), "num_images": int(np.isin(y, idx).sum())}
    meta = {"class_names": names, "split_source": source, "images_per_class": 600,
            "image_shape": [32, 32, 3], "split_stats": stats}
    json.dump(meta, open(os.path.join(DATA, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(f"[划分] 来源: {source}")
    for k, v in stats.items():
        print(f"  {k:<5s} {v['num_classes']:>3d} 类  {v['num_images']:>6d} 张")
    print("[完成] data/images.npy, data/labels.npy, data/meta.json, splits/split.json")


if __name__ == "__main__":
    main()
