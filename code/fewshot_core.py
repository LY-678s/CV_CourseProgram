"""fewshot_core.py

少样本图像识别中的原型估计与转导修正：核心可复用函数。

对应实验清单里的四个组件：
    B1  ProtoNet 原型均值基线           prototypes_mean + cosine_logits
    M1  鲁棒原型（一致性加权 / 截尾）    prototypes_robust
    M2  转导修正（query 软分配回更新）   refine_transductive
    --  episode 采样、评测、置信区间     sample_episode / run_episodes / bootstrap_ci

约定：
    * 所有特征都已 L2 归一化，相似度用内积（等价于余弦）。
    * 所有随机性由 seed 控制；同一批 episode 供所有方法复用，才能做配对比较。
    * 依赖只有 numpy。

自检：python3 fewshot_core.py
"""

from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------
# 基础工具
# ----------------------------------------------------------------------------
def l2norm(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + eps)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (e.sum(axis=axis, keepdims=True) + 1e-12)


def bootstrap_ci(accs: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """对 episode 准确率做 bootstrap，返回 (均值, 下界, 上界)。"""
    rng = np.random.default_rng(seed)
    n = len(accs)
    means = np.array([accs[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(accs.mean()), float(lo), float(hi)


# ----------------------------------------------------------------------------
# episode 采样
# ----------------------------------------------------------------------------
def sample_episode(labels: np.ndarray, n_way: int, k_shot: int, n_query: int,
                   rng: np.random.Generator):
    """抽一个 episode：n_way 个类，每类 k_shot 个支持样本 + n_query 个查询样本。

    返回 (support 索引, query 索引, 选中的类 id)。
    """
    classes = np.unique(labels)
    chosen = rng.choice(classes, n_way, replace=False)
    s_idx, q_idx = [], []
    for c in chosen:
        pool = np.flatnonzero(labels == c)
        pick = rng.permutation(pool)[: k_shot + n_query]
        s_idx.extend(pick[:k_shot])
        q_idx.extend(pick[k_shot:])
    return np.asarray(s_idx), np.asarray(q_idx), chosen


def to_local_labels(y: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """把全局类 id 映射成 0..n_way-1。"""
    lut = {int(c): i for i, c in enumerate(chosen)}
    return np.array([lut[int(v)] for v in y])


# ----------------------------------------------------------------------------
# B1 / M1 原型估计
# ----------------------------------------------------------------------------
def prototypes_mean(feat_s: np.ndarray, y_s: np.ndarray, n_way: int) -> np.ndarray:
    """ProtoNet 原型：类内支持特征的算术平均，再归一化（Snell et al., 2017）。"""
    proto = np.zeros((n_way, feat_s.shape[1]), dtype=feat_s.dtype)
    for c in range(n_way):
        proto[c] = feat_s[y_s == c].mean(0)
    return l2norm(proto)


def prototypes_robust(feat_s: np.ndarray, y_s: np.ndarray, n_way: int,
                      beta: float = 2.0, trim: float = 0.0) -> np.ndarray:
    """M1 鲁棒原型：按"与同类其余支持样本的平均余弦"给权重。

    beta     : 权重锐度，越大越接近只保留最一致的那一个样本
    trim     : 丢弃权重最低的这部分比例（0 表示不丢），至少保留 1 个

    k_shot == 1 时退化为普通原型（这是方法本身的适用边界，不是 bug）。
    """
    d = feat_s.shape[1]
    proto = np.zeros((n_way, d), dtype=feat_s.dtype)
    for c in range(n_way):
        v = feat_s[y_s == c]
        k = len(v)
        if k == 1:
            proto[c] = v[0]
            continue
        sim = v @ v.T
        np.fill_diagonal(sim, 0.0)
        # 只在“同类其余样本”上取平均：对角线置 0 后除以 k-1
        consistency = sim.sum(1) / (k - 1)        # 每个样本与同类其余样本的平均余弦
        w = softmax(beta * consistency)
        if trim > 0:
            keep = max(1, int(round(k * (1.0 - trim))))
            top = np.argsort(-w)[:keep]
            mask = np.zeros(k, dtype=bool)
            mask[top] = True
            w = np.where(mask, w, 0.0)
            w = w / (w.sum() + 1e-12)
        proto[c] = (w[:, None] * v).sum(0)
    return l2norm(proto)


def cosine_logits(feat_q: np.ndarray, proto: np.ndarray, scale: float = 10.0) -> np.ndarray:
    return scale * (feat_q @ proto.T)


# ----------------------------------------------------------------------------
# M2 转导修正
# ----------------------------------------------------------------------------
def refine_transductive(feat_q: np.ndarray, proto: np.ndarray, tau: float = 0.2,
                        iters: int = 2, alpha: float = 1.0,
                        eps: float = 1e-8) -> np.ndarray:
    """用 query 特征的软分配回更新原型，迭代 iters 轮（简化版 soft k-means）。

    思路与 SIB / TIM 一类转导方法一致：同一个 episode 里的 query 是均衡的，
    它们的分布本身带信息，可以在没有标签的情况下把原型往数据密集处拉。
    这里固定 tau、alpha，不引入可学习参数。
    """
    p = proto.copy()
    for _ in range(iters):
        w = softmax(feat_q @ p.T / tau)           # 每个 query 对各类的软归属
        for c in range(len(p)):
            m = (w[:, c: c + 1] * feat_q).sum(0) / (w[:, c].sum() + eps)
            p[c] = l2norm(p[c] + alpha * l2norm(m))
    return p


# ----------------------------------------------------------------------------
# 评测
# ----------------------------------------------------------------------------
def corrupt_support(feat: np.ndarray, s_idx: np.ndarray, labels: np.ndarray,
                    frac: float, rng: np.random.Generator) -> np.ndarray:
    """模拟"支持集被污染"：按比例把支持样本换成别类样本的特征。

    真实场景对应：反光、遮挡、失焦、标注错误导致的支持图像不可靠。
    """
    out = feat.copy()
    n_bad = int(round(frac * len(s_idx)))
    if n_bad <= 0:
        return out
    bad = rng.choice(s_idx, n_bad, replace=False)
    for i in bad:
        other = rng.integers(0, len(labels))
        while labels[other] == labels[i]:
            other = rng.integers(0, len(labels))
        out[i] = feat[other]
    return out


def run_episodes(feat: np.ndarray, labels: np.ndarray, *, n_way: int, k_shot: int,
                 n_query: int, n_episodes: int, seed: int = 0,
                 corrupt_frac: float = 0.0, corrupt_seed: int | None = None,
                 trim: float = 0.0, beta: float = 2.0, tau: float = 0.2,
                 iters: int = 2, alpha: float = 1.0, scale: float = 10.0,
                 methods: tuple[str, ...] = ("proto", "robust", "trans", "robust+trans"),
                 ) -> dict[str, np.ndarray]:
    """在固定的一批 episode 上评测多种方法，返回 {方法名: 每个 episode 的准确率}。"""
    rng = np.random.default_rng(seed)
    crng = np.random.default_rng(corrupt_seed if corrupt_seed is not None else seed + 1)
    accs: dict[str, list[float]] = {m: [] for m in methods}

    for _ in range(n_episodes):
        s_idx, q_idx, chosen = sample_episode(labels, n_way, k_shot, n_query, rng)
        y_s = to_local_labels(labels[s_idx], chosen)
        y_q = to_local_labels(labels[q_idx], chosen)

        feat_used = feat if corrupt_frac <= 0 else corrupt_support(feat, s_idx, labels, corrupt_frac, crng)
        fs, fq = feat_used[s_idx], feat[q_idx]

        p_mean = prototypes_mean(fs, y_s, n_way)
        p_rob = prototypes_robust(fs, y_s, n_way, beta=beta, trim=trim)

        for m in methods:
            if m == "proto":
                logits = cosine_logits(fq, p_mean, scale)
            elif m == "robust":
                logits = cosine_logits(fq, p_rob, scale)
            elif m == "trans":
                logits = cosine_logits(fq, refine_transductive(fq, p_mean, tau, iters, alpha), scale)
            elif m == "robust+trans":
                logits = cosine_logits(fq, refine_transductive(fq, p_rob, tau, iters, alpha), scale)
            else:
                raise ValueError(m)
            accs[m].append(float((logits.argmax(1) == y_q).mean()))
    return {m: np.asarray(v) for m, v in accs.items()}


# ----------------------------------------------------------------------------
# 自检：合成特征上验证代码能跑、方向符合预期
# ----------------------------------------------------------------------------
def _make_synthetic(n_classes: int = 100, d: int = 128, per_class: int = 60,
                    noise: float = 2.6, seed: int = 0):
    rng = np.random.default_rng(seed)
    centers = l2norm(rng.normal(size=(n_classes, d)))
    feat, labels = [], []
    for c in range(n_classes):
        x = centers[c] + noise * rng.normal(size=(per_class, d)) / np.sqrt(d)
        feat.append(l2norm(x))
        labels.extend([c] * per_class)
    return np.concatenate(feat), np.asarray(labels)


if __name__ == "__main__":
    feat, labels = _make_synthetic()
    print(f"合成数据: {feat.shape[0]} 个样本 x {feat.shape[1]} 维, {len(np.unique(labels))} 类")

    for k_shot in (1, 5):
        print(f"\n=== 5-way {k_shot}-shot, 干净支持集 ===")
        res = run_episodes(feat, labels, n_way=5, k_shot=k_shot, n_query=15,
                           n_episodes=200, seed=1, corrupt_frac=0.0)
        for m, a in res.items():
            mu, lo, hi = bootstrap_ci(a)
            print(f"  {m:<12s} {mu*100:5.2f}%  [{lo*100:.2f}, {hi*100:.2f}]")

        print(f"=== 5-way {k_shot}-shot, 支持集 40% 被污染 ===")
        res = run_episodes(feat, labels, n_way=5, k_shot=k_shot, n_query=15,
                           n_episodes=200, seed=1, corrupt_frac=0.4)
        for m, a in res.items():
            mu, lo, hi = bootstrap_ci(a)
            print(f"  {m:<12s} {mu*100:5.2f}%  [{lo*100:.2f}, {hi*100:.2f}]")

    print("\n自检完成：以上数字是合成特征上的，只用来确认代码通路和实验逻辑，"
          "真实结论以 CIFAR-FS 上的结果为准。")
