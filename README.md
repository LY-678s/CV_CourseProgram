# 少样本识别中的原型估计与转导修正


在 CIFAR-FS 上对 5-way 1-shot / 5-shot 图像识别做配对评测，比较三种不引入可训练参数的原型修正思路：

| 记号 | 方法 | 一句话说明 |
|---|---|---|
| B1 | 均值原型（Prototypical Network） | 类原型取支持特征的算术平均，查询按余弦相似度归类 |
| M1 | 一致性加权原型 | 按类内平均余弦相似度 softmax(β·sᵢ) 给支持样本加权，可截尾；K=1 时退化为 B1 |
| M2 | 转导修正 | 用查询样本的软归属迭代更新原型，温度 τ，轮数 iters |

全部方法共享同一套冻结的 ResNet-18（CIFAR 版，512 维）特征，同一批 episode，报告 95% bootstrap 置信区间。

## 主要结果

5-way、每类 15 张查询图、2000 个 episode、特征为 CIFAR 版 ResNet-18 从零训练 50 轮：

| 方法 | 1-shot | 5-shot |
|---|---|---|
| B1 均值原型 | 65.57 [65.09, 66.08] | 79.25 [78.88, 79.63] |
| B1 + M1 | 65.57 [65.09, 66.08] | 79.12 [78.75, 79.49] |
| B1 + M2 | 73.16 [72.62, 73.70] | 82.32 [81.95, 82.67] |
| M1 + M2 | 73.16 [72.62, 73.70] | 82.21 [81.83, 82.56] |

- 转导修正 M2 是主要增益来源：1-shot 提升 7.59 个百分点，5-shot 提升 3.07 个百分点。
- 一致性加权 M1 在干净支持集上没有收益（β=0、trim=0 时最好），只在 5-shot 且支持集被污染时稳定回升约 0.7–1.0 个百分点。
- 支持集污染比例 0→0.6 时，M2 比基线高 5.3–7.3 个百分点（5-shot）。
- M2 的最优超参数为 τ=0.2、iters=2–3；τ=0.5 时明显变差。

## 仓库结构

```
.
├── code/
│   ├── fewshot_core.py        # 核心库：episode 采样、原型估计、评测、bootstrap CI
│   ├── prepare_data.py        # 下载 CIFAR-100，构建 CIFAR-FS 的 64/16/20 类划分
│   ├── extract_features.py    # 特征后端（pixels / resnet18_imagenet / resnet18_cifar）
│   ├── run_experiments.py     # 主结果、两组消融、支持集污染实验
│   ├── make_figures.py        # 生成四张图（主结果、消融热力图、污染曲线、PCA 投影）
│   ├── make_report.py         # 汇总 results/ 生成 Markdown 实验报告
│   ├── run_all.py             # 一键跑完全流程（跨平台，推荐）
│   └── run_all.sh             # 同上，Linux/macOS shell 版
├── 报告/                      # 自动生成的实验报告
├── data/ splits/ features/ results/ figures/   # 运行后生成
└── README.md
```

## 环境

- Python 3.10（Anaconda 环境亦可），numpy、matplotlib
- torch（仅 `--backend resnet18_cifar` / `resnet18_imagenet` 需要，GPU 可选）
- scikit-learn（仅 PCA 投影图和 `--tsne` 选项需要）

```bash
pip install numpy matplotlib scikit-learn torch
```

## 运行

### 一键运行

```bash
cd code
python run_all.py --backend resnet18_cifar --epochs 50 --episodes 2000
```

`run_all.py` 依次执行：下载数据 → 构建划分 → 提取特征 → 跑实验 → 画图 → 生成报告。
常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--backend` | `pixels` | `resnet18_cifar` 为论文所用设置；`pixels` 为像素原值，仅作通路自检 |
| `--epochs` | 50 | 仅 `resnet18_cifar` 使用 |
| `--device` | `auto` | `auto` / `cpu` / `cuda` / `cuda:0` |
| `--seed` | 2026 | 数据划分种子（实验 episode 种子固定为 1234） |
| `--episodes` | 2000 | 主表 episode 数（消融与鲁棒性默认 1000） |
| `--skip-data` | — | 已有 data/ 与 splits/ 时跳过数据准备 |
| `--dry-run` | — | 只打印将执行的命令 |

### 分步运行

```bash
cd code
python prepare_data.py --seed 2026
python extract_features.py --backend resnet18_cifar --epochs 50 --device cuda:0
python run_experiments.py --backend resnet18_cifar --episodes 2000
python make_figures.py
python make_report.py
```

`fewshot_core.py` 是一个库，不要直接运行；直接运行只会在合成特征上做自检，打印的数字不是实验结果。

## 输出

- `results/`：主表、M1 消融、M2 消融、1-shot / 5-shot 鲁棒性五张 CSV，以及 `summary.json`
- `figures/`：`fig1`–`fig4`（主结果、两组消融、PCA 投影），论文图 5-1 至 5-3 由同一组数字重绘
- `报告/实验报告.md`：表格、结论和插图汇总

## 说明与局限

- 支持集污染实验以「按比例把支持样本特征替换成别类特征」模拟不可靠样本，与真实图像的反光、遮挡、失焦仍有差距。
- M1、M2 的超参数是在测试类上扫描的，正式做法应在验证类上确定后再报告测试结果。
- M2 是 TIM、Hu 等工作的简化实现（没有互信息目标，也没有高斯化预处理），数字不能与文献公开结果直接比较。
- 特征提取器只在 64 个训练类上训练，验证类和测试类不参与特征学习。

## 数据与来源

数据集为公开的 CIFAR-100，划分方式沿用 CIFAR-FS；
