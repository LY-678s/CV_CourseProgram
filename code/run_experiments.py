"""run_experiments.py — 跑三组实验并写出结果文件。

实验内容：
  主结果     4 种方法 x 1-shot/5-shot，N 个 episode，报均值与 95% 置信区间
  消融 A     M1 的两个旋钮：beta（权重锐度）x trim（截尾比例）
  消融 B     M2 的两个旋钮：tau（温度）x iters（迭代轮数）
  鲁棒性     支持集按比例被污染时，四种方法的准确率

所有配置共用同一批 episode（同一 seed），因此是配对比较。

产物（--out 目录）：
  main.csv  ablation_beta_trim.csv  ablation_tau_iters.csv
  robustness_1shot.csv  robustness_5shot.csv  summary.json

用法：
  python3 run_experiments.py --backend pixels
  python3 run_experiments.py --backend resnet18_cifar --episodes 2000
  python3 run_experiments.py --smoke          # 合成特征、几十个 episode，几十秒跑完，只验通路
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fewshot_core as fc

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES = os.path.join(PROJECT, "features")

METHODS = ("proto", "robust", "trans", "robust+trans")
METHOD_CN = {"proto": "B1 ProtoNet", "robust": "B1+M1", "trans": "B1+M2", "robust+trans": "M1+M2"}


def load_features(backend: str):
    f = os.path.join(FEATURES, f"{backend}_test.npy")
    l = os.path.join(FEATURES, f"{backend}_test_labels.npy")
    m = os.path.join(FEATURES, f"{backend}_meta.json")
    for p in (f, l, m):
        if not os.path.exists(p):
            raise SystemExit(f"缺少 {p}，先运行 extract_features.py --backend {backend}")
    feat = np.load(f).astype(np.float32)
    labels = np.load(l).astype(np.int64)
    meta = json.load(open(m, encoding="utf-8"))
    return feat, labels, meta


def summarize(acc: np.ndarray) -> tuple[float, float, float]:
    mu, lo, hi = fc.bootstrap_ci(acc)
    return mu * 100, lo * 100, hi * 100


def write_csv(path: str, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  -> {os.path.relpath(path, PROJECT)}  {len(rows)} 行")


def run_main(feat, labels, args) -> list[dict]:
    rows = []
    for k in args.shots:
        t0 = time.time()
        res = fc.run_episodes(feat, labels, n_way=args.n_way, k_shot=k, n_query=args.n_query,
                              n_episodes=args.episodes, seed=args.seed, methods=METHODS)
        for m in METHODS:
            mu, lo, hi = summarize(res[m])
            rows.append({"shot": k, "method": m, "method_cn": METHOD_CN[m],
                         "acc": round(mu, 2), "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                         "episodes": args.episodes})
        print(f"  {k}-shot 完成，用时 {time.time()-t0:.1f}s")
    return rows


def run_ablation_beta_trim(feat, labels, args) -> list[dict]:
    rows = []
    for beta in args.betas:
        for trim in args.trims:
            res = fc.run_episodes(feat, labels, n_way=args.n_way, k_shot=5, n_query=args.n_query,
                                  n_episodes=args.ablation_episodes, seed=args.seed,
                                  beta=beta, trim=trim, methods=("proto", "robust"))
            mu, lo, hi = summarize(res["robust"])
            pmu, _, _ = summarize(res["proto"])
            rows.append({"beta": beta, "trim": trim, "acc": round(mu, 2),
                         "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                         "proto_acc": round(pmu, 2), "episodes": args.ablation_episodes})
    return rows


def run_ablation_tau_iters(feat, labels, args) -> list[dict]:
    rows = []
    for tau in args.taus:
        for iters in args.iters:
            res = fc.run_episodes(feat, labels, n_way=args.n_way, k_shot=5, n_query=args.n_query,
                                  n_episodes=args.ablation_episodes, seed=args.seed,
                                  tau=tau, iters=iters, methods=("trans",))
            mu, lo, hi = summarize(res["trans"])
            rows.append({"tau": tau, "iters": iters, "acc": round(mu, 2),
                         "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                         "episodes": args.ablation_episodes})
    return rows


def run_robustness(feat, labels, args, k_shot: int) -> list[dict]:
    rows = []
    for frac in args.fracs:
        res = fc.run_episodes(feat, labels, n_way=args.n_way, k_shot=k_shot, n_query=args.n_query,
                              n_episodes=args.robust_episodes, seed=args.seed,
                              corrupt_frac=frac, methods=METHODS)
        for m in METHODS:
            mu, lo, hi = summarize(res[m])
            rows.append({"k_shot": k_shot, "corrupt_frac": frac, "method": m,
                         "acc": round(mu, 2), "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                         "episodes": args.robust_episodes})
        print(f"  {k_shot}-shot 污染 {frac:.1f} 完成")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="跑主结果、消融与鲁棒性实验")
    ap.add_argument("--backend", default="pixels")
    ap.add_argument("--out", default="results")
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--ablation-episodes", type=int, default=1000)
    ap.add_argument("--robust-episodes", type=int, default=1000)
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--n-way", type=int, default=5)
    ap.add_argument("--n-query", type=int, default=15)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0, 8.0])
    ap.add_argument("--trims", type=float, nargs="+", default=[0.0, 0.2])
    ap.add_argument("--taus", type=float, nargs="+", default=[0.1, 0.2, 0.5])
    ap.add_argument("--iters", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6])
    ap.add_argument("--smoke", action="store_true", help="用合成特征快速验证通路")
    args = ap.parse_args()

    if args.smoke:
        feat, labels = fc._make_synthetic(n_classes=100, d=128, per_class=40, noise=2.6)
        args.backend, args.out = "synthetic", "results_smoke"
        args.episodes, args.ablation_episodes, args.robust_episodes = 40, 30, 30
        args.betas, args.trims, args.taus, args.iters = [1.0, 2.0], [0.0], [0.2], [1, 2]
        meta = {"dim": 128, "splits": {"test": {"num": len(labels), "classes": []}}}
        print("[smoke] 合成特征，只验证代码通路，数字无研究意义")
    else:
        feat, labels, meta = load_features(args.backend)
        print(f"[特征] {args.backend}: {feat.shape}, {len(np.unique(labels))} 类")

    out = os.path.join(PROJECT, args.out)
    os.makedirs(out, exist_ok=True)
    t_start = time.time()

    print("[1/4] 主结果")
    main_rows = run_main(feat, labels, args)
    write_csv(os.path.join(out, "main.csv"), main_rows,
              ["shot", "method", "method_cn", "acc", "ci_low", "ci_high", "episodes"])

    print("[2/4] 消融：beta x trim")
    bt_rows = run_ablation_beta_trim(feat, labels, args)
    write_csv(os.path.join(out, "ablation_beta_trim.csv"), bt_rows,
              ["beta", "trim", "acc", "ci_low", "ci_high", "proto_acc", "episodes"])

    print("[3/4] 消融：tau x iters")
    ti_rows = run_ablation_tau_iters(feat, labels, args)
    write_csv(os.path.join(out, "ablation_tau_iters.csv"), ti_rows,
              ["tau", "iters", "acc", "ci_low", "ci_high", "episodes"])

    print("[4/4] 污染鲁棒性")
    rob = {}
    for k in args.shots:
        rob[k] = run_robustness(feat, labels, args, k)
        write_csv(os.path.join(out, f"robustness_{k}shot.csv"), rob[k],
                  ["k_shot", "corrupt_frac", "method", "acc", "ci_low", "ci_high", "episodes"])

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backend": args.backend,
        "feature_dim": int(feat.shape[1]),
        "num_test_samples": int(len(labels)),
        "num_test_classes": int(len(np.unique(labels))),
        "feature_meta": meta,
        "protocol": {"n_way": args.n_way, "n_query": args.n_query, "shots": args.shots,
                     "episodes_main": args.episodes, "episodes_ablation": args.ablation_episodes,
                     "episodes_robust": args.robust_episodes, "seed": args.seed},
        "grids": {"beta": args.betas, "trim": args.trims, "tau": args.taus,
                  "iters": args.iters, "corrupt_frac": args.fracs},
        "main": main_rows,
        "elapsed_sec": round(time.time() - t_start, 1),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "platform": platform.platform()},
    }
    json.dump(summary, open(os.path.join(out, "summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"[完成] 结果在 {out}，总用时 {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
