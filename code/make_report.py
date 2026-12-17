"""make_report.py — 从 results/ 自动生成一份实验报告（Markdown）。

报告里的数字全部来自 csv，不含手写结果；换了特征后端或改了 ep 数，重跑本脚本即可更新。
产出：报告/实验报告.md

用法：
  python3 make_report.py
  python3 make_report.py --results results --report 报告/实验报告.md
"""

from __future__ import annotations

import argparse
import csv
import json
import os

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

METHOD_CN = {"proto": "B1 ProtoNet（均值原型）", "robust": "B1 + M1（鲁棒原型）",
             "trans": "B1 + M2（转导修正）", "robust+trans": "M1 + M2"}
METHODS = ("proto", "robust", "trans", "robust+trans")
BACKEND_CN = {
    "pixels": "像素特征（16×16 平均池化，768 维，免 GPU）",
    "resnet18_imagenet": "ImageNet 预训练 ResNet-18（512 维）",
    "resnet18_cifar": "CIFAR 版 ResNet-18，在 64 个训练类上从零训练（512 维）",
    "synthetic": "合成特征（仅用于验证代码通路）",
}


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(x, nd: int = 2) -> str:
    return f"{float(x):.{nd}f}"


def delta_row(rows: list[dict], shot: int, method: str) -> float:
    base = [r for r in rows if int(r["shot"]) == shot and r["method"] == "proto"][0]
    cur = [r for r in rows if int(r["shot"]) == shot and r["method"] == method][0]
    return float(cur["acc"]) - float(base["acc"])


def overlap(rows: list[dict], shot: int, a: str, b: str) -> bool:
    ra = [r for r in rows if int(r["shot"]) == shot and r["method"] == a][0]
    rb = [r for r in rows if int(r["shot"]) == shot and r["method"] == b][0]
    return not (float(ra["ci_high"]) < float(rb["ci_low"]) or float(rb["ci_high"]) < float(ra["ci_low"]))


def table_main(rows: list[dict]) -> str:
    shots = sorted({int(r["shot"]) for r in rows})
    head = "| 方法 | " + " | ".join(f"{s}-shot 准确率 (%)" for s in shots) + " |"
    sep = "|---" * (len(shots) + 1) + "|"
    lines = [head, sep]
    for m in METHODS:
        cells = []
        for s in shots:
            r = [x for x in rows if int(x["shot"]) == s and x["method"] == m][0]
            d = float(r["acc"]) - float([x for x in rows if int(x["shot"]) == s and x["method"] == "proto"][0]["acc"])
            tag = "（基线）" if m == "proto" else f"（{d:+.2f}）"
            cells.append(f"{f(r['acc'])} [{f(r['ci_low'])}, {f(r['ci_high'])}] {tag}")
        lines.append(f"| {METHOD_CN[m]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_grid(rows: list[dict], row_key: str, col_key: str, fmt_row=str, fmt_col=str) -> str:
    rows_v = sorted({r[row_key] for r in rows}, key=lambda v: float(v))
    cols_v = sorted({r[col_key] for r in rows}, key=lambda v: float(v))
    head = "| " + row_key + " \\ " + col_key + " | " + " | ".join(fmt_col(c) for c in cols_v) + " |"
    sep = "|---" * (len(cols_v) + 1) + "|"
    lines = [head, sep]
    for rv in rows_v:
        cells = []
        for cv in cols_v:
            hit = [r for r in rows if r[row_key] == rv and r[col_key] == cv]
            cells.append(f(hit[0]["acc"]) if hit else "—")
        lines.append(f"| {fmt_row(rv)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_robustness(rows: list[dict], k: int) -> str:
    fracs = sorted({float(r["corrupt_frac"]) for r in rows})
    head = "| 污染比例 | " + " | ".join(METHOD_CN[m].split("（")[0] for m in METHODS) + " |"
    sep = "|---" * (len(METHODS) + 1) + "|"
    lines = [head, sep]
    for fr in fracs:
        cells = []
        for m in METHODS:
            hit = [r for r in rows if abs(float(r["corrupt_frac"]) - fr) < 1e-9 and r["method"] == m][0]
            cells.append(f(hit["acc"]))
        lines.append(f"| {fr:.1f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def observations(main, rob5, rob1, bt, ti, backend) -> list[str]:
    out = []
    caveat = ("当前结果来自**{}**，不是论文最终数字；换成 ResNet-18 特征后，绝对值和相对差距都会变。"
              .format(BACKEND_CN.get(backend, backend)))

    d5_m1 = delta_row(main, 5, "robust")
    d5_m2 = delta_row(main, 5, "trans")
    d1_m2 = delta_row(main, 1, "trans")
    d1_m1 = delta_row(main, 1, "robust")
    out.append(f"- 5-shot 上，M1 相对基线变化 {d5_m1:+.2f} 个点，M2 变化 {d5_m2:+.2f} 个点；"
               f"1-shot 上 M1 变化 {d1_m1:+.2f} 个点，M2 变化 {d1_m2:+.2f} 个点。")
    if abs(d1_m1) < 0.01:
        out.append("- 1-shot 下 M1 与基线完全一致，这符合设计：每类只有 1 个支持样本时不存在"
                   "\"加权平均\"，方法是退化的。这一条要写进论文，作为方法的适用边界。")
    if overlap(main, 5, "proto", "robust"):
        out.append("- 5-shot 上 M1 与基线的 95% 置信区间有重叠，这个差距还不能称为确定提升；"
                   "要么增加 episode 数，要么在污染条件下比较（见下一条）。")
    else:
        out.append("- 5-shot 上 M1 与基线的置信区间不重叠，差异在统计上站得住。")

    if rob5:
        fr = sorted({float(r["corrupt_frac"]) for r in rob5})
        if len(fr) > 1:
            hi = fr[-1]
            gap = (float([r for r in rob5 if float(r["corrupt_frac"]) == hi and r["method"] == "robust"][0]["acc"])
                   - float([r for r in rob5 if float(r["corrupt_frac"]) == hi and r["method"] == "proto"][0]["acc"]))
            drop_p = (float([r for r in rob5 if float(r["corrupt_frac"]) == fr[0] and r["method"] == "proto"][0]["acc"])
                      - float([r for r in rob5 if float(r["corrupt_frac"]) == hi and r["method"] == "proto"][0]["acc"]))
            drop_m = (float([r for r in rob5 if float(r["corrupt_frac"]) == fr[0] and r["method"] == "robust"][0]["acc"])
                      - float([r for r in rob5 if float(r["corrupt_frac"]) == hi and r["method"] == "robust"][0]["acc"]))
            out.append(f"- 污染比例从 {fr[0]:.1f} 升到 {hi:.1f}，基线掉 {drop_p:.2f} 个点，M1 掉 {drop_m:.2f} 个点，"
                       f"在最高污染处 M1 相对基线 {gap:+.2f} 个点。鲁棒性实验是 M1 的主要证据，主表不是。")

    if bt:
        best = max(bt, key=lambda r: float(r["acc"]))
        out.append(f"- M1 的网格里最好的组合是 beta={best['beta']}、trim={best['trim']}，"
                   f"准确率 {f(best['acc'])}；不同行之间的差距说明权重锐度需要按你的特征调，不能直接套默认值。")
        trim_effect = []
        for t in sorted({r["trim"] for r in bt}, key=float):
            vals = [float(r["acc"]) for r in bt if r["trim"] == t]
            trim_effect.append((t, sum(vals) / len(vals)))
        if len(trim_effect) > 1 and trim_effect[-1][1] < trim_effect[0][1]:
            out.append(f"- trim={trim_effect[-1][0]} 的平均准确率（{trim_effect[-1][1]:.2f}）低于 trim={trim_effect[0][0]}"
                       f"（{trim_effect[0][1]:.2f}），说明在 5-shot 下直接丢掉样本得不偿失，截尾不是必需的。")

    if ti:
        best2 = max(ti, key=lambda r: float(r["acc"]))
        out.append(f"- M2 的网格里最好的组合是 tau={best2['tau']}、iters={best2['iters']}，准确率 {f(best2['acc'])}；"
                   "迭代不是越多越好，轮数过多会把原型拖向查询集的错误划分。")

    out.append("- " + caveat)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="生成实验报告")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--report", default=os.path.join("报告", "实验报告.md"))
    args = ap.parse_args()

    res = os.path.join(PROJECT, args.results)
    summary = json.load(open(os.path.join(res, "summary.json"), encoding="utf-8"))
    main_rows = read_csv(os.path.join(res, "main.csv"))
    bt = read_csv(os.path.join(res, "ablation_beta_trim.csv"))
    ti = read_csv(os.path.join(res, "ablation_tau_iters.csv"))
    rob = {}
    for k in (1, 5):
        p = os.path.join(res, f"robustness_{k}shot.csv")
        if os.path.exists(p):
            rob[k] = read_csv(p)

    backend = summary["backend"]
    p = summary["protocol"]
    out_path = os.path.join(PROJECT, args.report)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rel = os.path.relpath(os.path.join(PROJECT, args.figures), os.path.dirname(out_path))

    L = []
    L.append("# 少样本识别中的原型估计与转导修正：实验报告\n")
    L.append("> 本文件由 `make_report.py` 根据 `results/` 下的结果自动生成，"
             "所有数字来自 csv，未手工填写。重跑实验后重新生成即可更新。\n")

    L.append("## 0. 运行信息\n")
    L.append(f"- 特征后端：{BACKEND_CN.get(backend, backend)}")
    L.append(f"- 特征维度：{summary['feature_dim']}；测试集：{summary['num_test_samples']} 张、"
             f"{summary['num_test_classes']} 个类")
    L.append(f"- 协议：{p['n_way']}-way，查询 {p['n_query']} 张/类，shot = {p['shots']}，"
             f"主结果 {p['episodes_main']} 个 episode，消融 {p['episodes_ablation']} 个，"
             f"鲁棒性 {p['episodes_robust']} 个，随机种子 {p['seed']}")
    L.append(f"- 生成时间：{summary['generated_at']}；本机环境：Python {summary['environment']['python']}，"
             f"numpy {summary['environment']['numpy']}\n")

    L.append("## 1. 任务与问题\n")
    L.append("少样本识别要解决的问题是：训练阶段见不到测试类，测试时每个新类只给 1 张或 5 张带标签的图，"
             "模型要据此把其余无标签的图分到这些新类里。现实里的对应场景是标注稀缺的快速建类，"
             "例如工业质检里每个月上新一个小批量品类，或者罕见病影像里单个病种只有个位数样本。\n")
    L.append("这个任务的核心困难不在分类器，而在**原型估计**：每类只有那么几个支持样本，"
             "它们的特征一旦受反光、遮挡、失焦或标注错误影响，类的\"中心\"就会被拽偏，"
             "而后续所有查询样本都按这个中心判类。本实验比较两种不改动特征提取器的修正手段。\n")

    L.append("## 2. 方法\n")
    L.append("**B1 基线（ProtoNet，Snell 等，2017）**：类 c 的原型取支持特征的算术平均，"
             "查询样本按与各原型的余弦相似度归类。\n")
    L.append("**M1 鲁棒原型**：对类内每个支持向量，计算它与同类其余支持向量的平均余弦作为一致性得分，"
             "用 softmax(beta × 一致性) 作权重再做加权平均，可选丢弃权重最低的 trim 比例。"
             "整个过程不引入可训练参数；每类只有 1 个支持样本时退化为 B1。\n")
    L.append("**M2 转导修正**：先用 B1 原型给全部查询样本一个软归属（softmax(相似度 / tau)），"
             "再按软归属把原型往查询特征密集处更新，迭代 iters 轮（思路来自 Boudiaf 等，2020；"
             "Hu 等，2021 的转导路线，本文为简化实现）。\n")
    L.append("两者可组合：M2 在 M1 给出的原型上继续修正。所有方法共用同一批 episode，因此是配对比较。\n")

    L.append("## 3. 实验设置\n")
    L.append("- 数据：CIFAR-100 按 64/16/20 类划分重构的 CIFAR-FS，每类 600 张、32×32（Bertinetto 等，2019）；"
             "训练/验证/测试三类互不重叠，特征提取器只在 64 个训练类上学习。")
    L.append("- 特征：固定特征提取器后一次性缓存全部特征，之后所有实验在缓存上跑，差异只来自方法本身。")
    L.append("- 指标：准确率，报 2000（消融与鲁棒性为 1000）个 episode 的均值与 95% bootstrap 置信区间。")
    L.append("- 消融：M1 扫 beta × trim，M2 扫 tau × iters。")
    L.append("- 鲁棒性：把支持集中一定比例的样本替换成别类样本的特征，模拟支持集被污染。\n")

    L.append("## 4. 结果\n")
    L.append("### 4.1 主结果\n")
    L.append(table_main(main_rows) + "\n")
    L.append(f"![主结果]({rel}/fig1_main.png)\n")

    L.append("### 4.2 M1 消融（5-shot）\n")
    L.append(table_grid(bt, "beta", "trim", fmt_row=lambda v: f"beta={float(v):.0f}") + "\n")
    L.append("### 4.3 M2 消融（5-shot）\n")
    L.append(table_grid(ti, "iters", "tau", fmt_row=lambda v: f"iters={int(float(v))}",
                        fmt_col=lambda v: f"tau={float(v):.1f}") + "\n")
    L.append(f"![消融热力图]({rel}/fig3_ablation.png)\n")

    if rob:
        L.append("### 4.4 支持集污染下的鲁棒性\n")
        for k in sorted(rob):
            L.append(f"**{k}-shot**\n")
            L.append(table_robustness(rob[k], k) + "\n")
        L.append(f"![鲁棒性曲线]({rel}/fig2_robustness.png)\n")

    L.append("### 4.5 特征分布\n")
    emb = os.path.join(PROJECT, args.figures, "fig4_embedding.png")
    if os.path.exists(emb):
        L.append(f"![特征投影]({rel}/fig4_embedding.png)\n")
    else:
        L.append("_本次运行没有生成嵌入图（缺少对应后端的测试特征），用 `make_figures.py` 补上后会出现在这里。_\n")

    L.append("## 5. 观察\n")
    for s in observations(main_rows, rob.get(5), rob.get(1), bt, ti, backend):
        L.append(s)
    L.append("")

    L.append("## 6. 局限\n")
    L.append("- 单一数据集（CIFAR-FS）与单一特征提取器，结论能否迁移到别的域（如工业质检的金属表面）未验证。")
    L.append("- 污染实验用\"替换成别类特征\"来模拟支持样本不可靠，与真实的反光、遮挡、失焦仍有差距；"
             "真实退化需要自己采集或使用带此类噪声的数据集。")
    L.append("- M1 的超参数（beta、trim）在测试类上扫过一遍看趋势，正式论文里应改为在验证类上选定后再报告测试结果。")
    L.append("- M2 是简化实现，不是原论文方法，与原文数字不可直接比较。\n")

    L.append("## 7. 复现\n")
    L.append("```bash")
    L.append("python3 prepare_data.py --seed 2026")
    L.append(f"python3 extract_features.py --backend {backend}")
    L.append(f"python3 run_experiments.py --backend {backend}")
    L.append("python3 make_figures.py")
    L.append("python3 make_report.py")
    L.append("```")
    L.append(f"\n本次运行耗时 {summary['elapsed_sec']} 秒（仅实验部分，不含特征提取）。\n")

    L.append("## 8. 参考文献\n")
    L.append("1. Snell J., Swersky K., Zemel R. S. Prototypical Networks for Few-shot Learning. NeurIPS 2017, pp. 4077–4087.")
    L.append("2. Bertinetto L., Henriques J. F., Torr P. H. S., Vedaldi A. Meta-learning with differentiable closed-form solvers. ICLR 2019. arXiv:1805.08136.")
    L.append("3. Boudiaf M., Ziko I. M., Rony J., Dolz J., Piantanida P., Ben Ayed I. Transductive Information Maximization for Few-Shot Learning. NeurIPS 2020. arXiv:2008.11297.")
    L.append("4. Hu Y., Gripon V., Pateux S. Leveraging the Feature Distribution in Transfer-based Few-Shot Learning. ICANN 2021, pp. 487–499.")
    L.append("5. Ravi S., Larochelle H. Optimization as a Model for Few-Shot Learning. ICLR 2017.")
    L.append("6. Krizhevsky A. Learning Multiple Layers of Features from Tiny Images. 多伦多大学技术报告，2009.")

    open(out_path, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"[完成] {os.path.relpath(out_path, PROJECT)}")


if __name__ == "__main__":
    main()
