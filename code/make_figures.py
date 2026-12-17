"""make_figures.py — 从 results/ 的 csv 画图。

产出（figures/ 目录）：
  fig1_main.png          主结果：四种方法在 1-shot / 5-shot 上的准确率（带 95% 置信区间）
  fig2_robustness.png    支持集被污染时的准确率曲线（1-shot / 5-shot 两个子图）
  fig3_ablation.png      M1 的 beta x trim、M2 的 tau x iters 两组热力图
  fig4_embedding.png     测试类特征的二维投影（默认 PCA，可加 --tsne）

用法：
  python3 make_figures.py
  python3 make_figures.py --results results --figures figures --tsne
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

METHODS = ("proto", "robust", "trans", "robust+trans")
LABELS = {"proto": "B1 ProtoNet", "robust": "B1+M1", "trans": "B1+M2", "robust+trans": "M1+M2"}
COLORS = {"proto": "#7f7f7f", "robust": "#1f77b4", "trans": "#ff7f0e", "robust+trans": "#d62728"}


def setup_cjk_font() -> None:
    """找一个中文字体。Windows 自带的雅黑/黑体、Linux 上的 Noto、macOS 上的苹方都认。"""
    from matplotlib import font_manager as fm
    roots = ["C:/Windows/Fonts", os.path.expanduser("~/AppData/Local/Microsoft/Windows/Fonts"),
             "/usr/local/share/fonts/lightread-writing", os.path.expanduser("~/.fonts"),
             "/usr/share/fonts", "/System/Library/Fonts", os.path.expanduser("~/Library/Fonts")]
    keys = ("notosanssc", "notoserifsc", "sourcehansans", "msyh", "simhei", "simsun", "pingfang")
    hits = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            for f in files:
                if not f.lower().endswith((".ttf", ".otf", ".ttc")):
                    continue
                if f.lower().replace(" ", "").replace("-", "").startswith(keys):
                    hits.append(os.path.join(dirpath, f))

    for cand in hits:
        try:
            fm.fontManager.addfont(cand)
        except Exception:
            continue                                  # 某些 .ttc 不支持直接加载，跳过继续试下一个
    names = [fm.FontProperties(fname=c).get_name() for c in hits]
    fallback = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "Source Han Sans SC", "PingFang SC"]
    matplotlib.rcParams["font.sans-serif"] = names + fallback + list(matplotlib.rcParams["font.sans-serif"])
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["axes.unicode_minus"] = False
    if not hits:
        print("[提示] 没有找到中文字体，图上的中文可能显示成方块。"
              "Windows 自带雅黑，正常不会出现；Linux 装一个 Noto Sans SC 即可。")


def read_csv(path: str) -> list[dict]:
    if not os.path.exists(path):
        raise SystemExit(f"缺少 {path}，先运行 run_experiments.py")
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig_main(rows: list[dict], out: str) -> None:
    shots = sorted({int(r["shot"]) for r in rows})
    data = {(int(r["shot"]), r["method"]): r for r in rows}
    x = np.arange(len(shots))
    w = 0.8 / len(METHODS)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, m in enumerate(METHODS):
        acc = [float(data[(s, m)]["acc"]) for s in shots]
        lo = [float(data[(s, m)]["acc"]) - float(data[(s, m)]["ci_low"]) for s in shots]
        hi = [float(data[(s, m)]["ci_high"]) - float(data[(s, m)]["acc"]) for s in shots]
        ax.bar(x + (i - 1.5) * w, acc, w, yerr=[lo, hi], capsize=3,
               label=LABELS[m], color=COLORS[m], edgecolor="white", linewidth=0.6)
        for xi, a in zip(x + (i - 1.5) * w, acc):
            ax.text(xi, a + 1.2, f"{a:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}-shot" for s in shots])
    ax.set_ylabel("准确率 (%)")
    ax.set_title("主结果：5-way 少样本识别（误差棒为 95% 置信区间）")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.10))
    ax.set_ylim(0, min(100, max(float(r["ci_high"]) for r in rows) + 8))
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_robustness(paths: dict[int, str], out: str) -> None:
    ks = sorted(paths)
    fig, axes = plt.subplots(1, len(ks), figsize=(5.2 * len(ks), 4.0), squeeze=False)
    for ax, k in zip(axes[0], ks):
        rows = read_csv(paths[k])
        for m in METHODS:
            rs = sorted([r for r in rows if r["method"] == m], key=lambda r: float(r["corrupt_frac"]))
            xs = [float(r["corrupt_frac"]) for r in rs]
            ys = [float(r["acc"]) for r in rs]
            lo = [float(r["acc"]) - float(r["ci_low"]) for r in rs]
            hi = [float(r["ci_high"]) - float(r["acc"]) for r in rs]
            ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", ms=4, capsize=3,
                        label=LABELS[m], color=COLORS[m], linewidth=1.6)
        ax.set_xlabel("支持集被污染的比例")
        ax.set_ylabel("准确率 (%)")
        ax.set_title(f"{k}-shot，5-way")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("鲁棒性：支持样本不可靠时各方法的退化曲线")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_ablation(bt_rows: list[dict], ti_rows: list[dict], out: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    betas = sorted({float(r["beta"]) for r in bt_rows})
    trims = sorted({float(r["trim"]) for r in bt_rows})
    grid = np.zeros((len(betas), len(trims)))
    for r in bt_rows:
        grid[betas.index(float(r["beta"])), trims.index(float(r["trim"]))] = float(r["acc"])
    im0 = axes[0].imshow(grid, cmap="YlGnBu", aspect="auto")
    axes[0].set_xticks(range(len(trims)), [f"{t:.1f}" for t in trims])
    axes[0].set_yticks(range(len(betas)), [f"{b:.0f}" for b in betas])
    axes[0].set_xlabel("trim（截尾比例）")
    axes[0].set_ylabel("beta（权重锐度）")
    axes[0].set_title("M1 消融（5-shot）")
    for i in range(len(betas)):
        for j in range(len(trims)):
            axes[0].text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)

    taus = sorted({float(r["tau"]) for r in ti_rows})
    iters = sorted({int(r["iters"]) for r in ti_rows})
    grid2 = np.zeros((len(iters), len(taus)))
    for r in ti_rows:
        grid2[iters.index(int(r["iters"])), taus.index(float(r["tau"]))] = float(r["acc"])
    im1 = axes[1].imshow(grid2, cmap="YlOrRd", aspect="auto")
    axes[1].set_xticks(range(len(taus)), [f"{t:.1f}" for t in taus])
    axes[1].set_yticks(range(len(iters)), [str(i) for i in iters])
    axes[1].set_xlabel("tau（温度）")
    axes[1].set_ylabel("iters（迭代轮数）")
    axes[1].set_title("M2 消融（5-shot）")
    for i in range(len(iters)):
        for j in range(len(taus)):
            axes[1].text(j, i, f"{grid2[i, j]:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)

    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_embedding(backend: str, out: str, use_tsne: bool, n_show: int = 3000) -> None:
    feat_path = os.path.join(PROJECT, "features", f"{backend}_test.npy")
    lab_path = os.path.join(PROJECT, "features", f"{backend}_test_labels.npy")
    if not (os.path.exists(feat_path) and os.path.exists(lab_path)):
        print(f"[跳过] 没有 {backend} 的测试特征，画不了嵌入图")
        return
    feat = np.load(feat_path)
    lab = np.load(lab_path)
    rng = np.random.default_rng(0)
    sel = rng.choice(len(feat), size=min(n_show, len(feat)), replace=False)
    x, y = feat[sel], lab[sel]

    if use_tsne:
        from sklearn.manifold import TSNE
        emb = TSNE(n_components=2, init="pca", perplexity=30, random_state=0).fit_transform(x)
        name = "t-SNE"
    else:
        from sklearn.decomposition import PCA
        p = PCA(n_components=2, random_state=0).fit(x)
        emb = p.transform(x)
        name = f"PCA（前两主成分解释方差 {p.explained_variance_ratio_.sum()*100:.1f}%）"

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=y, cmap="tab20", s=6, alpha=0.75)
    ax.set_title(f"测试类特征投影（{name}）")
    ax.set_xlabel("维度 1")
    ax.set_ylabel("维度 2")
    ax.set_xticks([])
    ax.set_yticks([])
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03, ticks=range(len(np.unique(y))))
    cb.set_label("类别编号")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="画实验图")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--tsne", action="store_true", help="嵌入图用 t-SNE（慢一些，更清楚）")
    args = ap.parse_args()

    setup_cjk_font()
    res = os.path.join(PROJECT, args.results)
    fig_dir = os.path.join(PROJECT, args.figures)
    os.makedirs(fig_dir, exist_ok=True)

    summary_path = os.path.join(res, "summary.json")
    backend = json.load(open(summary_path, encoding="utf-8"))["backend"] if os.path.exists(summary_path) else "pixels"

    print("[1/4] 主结果柱状图")
    fig_main(read_csv(os.path.join(res, "main.csv")), os.path.join(fig_dir, "fig1_main.png"))

    print("[2/4] 鲁棒性曲线")
    paths = {k: os.path.join(res, f"robustness_{k}shot.csv") for k in (1, 5)}
    paths = {k: v for k, v in paths.items() if os.path.exists(v)}
    if paths:
        fig_robustness(paths, os.path.join(fig_dir, "fig2_robustness.png"))

    print("[3/4] 消融热力图")
    fig_ablation(read_csv(os.path.join(res, "ablation_beta_trim.csv")),
                 read_csv(os.path.join(res, "ablation_tau_iters.csv")),
                 os.path.join(fig_dir, "fig3_ablation.png"))

    print("[4/4] 特征投影")
    fig_embedding(backend, os.path.join(fig_dir, "fig4_embedding.png"), args.tsne)

    print(f"[完成] 图在 {fig_dir}")


if __name__ == "__main__":
    main()
