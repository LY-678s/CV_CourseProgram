"""run_all.py — 跨平台的一键入口（Windows / macOS / Linux 都能用）。

依次执行：准备数据 -> 提取特征 -> 跑实验 -> 画图 -> 生成报告。
不依赖 bash、不需要 WSL；Windows 上直接 `python run_all.py` 即可。

常用：
    python run_all.py                                  # 像素特征，几分钟跑通全流程
    python run_all.py --backend resnet18_cifar --device cuda:0 --epochs 50
    python run_all.py --skip-data                      # 数据已经准备好，跳过下载
    python run_all.py --dry-run                        # 只打印将要执行的命令

可选参数：
    --backend   pixels | resnet18_imagenet | resnet18_cifar（默认 pixels）
    --out       结果目录（默认 results）
    --figures   图目录（默认 figures）
    --report    报告路径（默认 报告/实验报告.md）
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd: list[str], dry: bool) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    if dry:
        return
    subprocess.run(cmd, cwd=HERE, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="一键跑完整个实验流程")
    ap.add_argument("--backend", default="pixels",
                    choices=["pixels", "resnet18_imagenet", "resnet18_cifar"])
    ap.add_argument("--epochs", type=int, default=50, help="resnet18_cifar 的训练轮数")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="auto", help="auto / cpu / cuda / cuda:0")
    ap.add_argument("--seed", type=int, default=2026, help="划分随机种子")
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--report", default=os.path.join("报告", "实验报告.md"))
    ap.add_argument("--skip-data", action="store_true", help="跳过 prepare_data.py")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    args = ap.parse_args()

    py = sys.executable or "python"
    print(f"[环境] Python {sys.version.split()[0]}  {py}")

    if not args.skip_data:
        print("\n==> [1/5] 准备数据与划分")
        run([py, "prepare_data.py", "--seed", str(args.seed)], args.dry_run)
    else:
        print("\n==> [1/5] 跳过数据准备（--skip-data）")

    print("\n==> [2/5] 提取特征")
    extract = [py, "extract_features.py", "--backend", args.backend]
    if args.backend == "resnet18_cifar":
        extract += ["--epochs", str(args.epochs), "--batch", str(args.batch), "--device", args.device]
    elif args.backend == "resnet18_imagenet":
        extract += ["--device", args.device]
    run(extract, args.dry_run)

    print("\n==> [3/5] 跑实验")
    run([py, "run_experiments.py", "--backend", args.backend,
         "--out", args.out, "--episodes", str(args.episodes)], args.dry_run)

    print("\n==> [4/5] 画图")
    run([py, "make_figures.py", "--results", args.out, "--figures", args.figures], args.dry_run)

    print("\n==> [5/5] 生成报告")
    run([py, "make_report.py", "--results", args.out,
         "--figures", args.figures, "--report", args.report], args.dry_run)

    if not args.dry_run:
        print(f"\n完成：结果 {args.out}/，图 {args.figures}/，报告 {args.report}")


if __name__ == "__main__":
    main()
