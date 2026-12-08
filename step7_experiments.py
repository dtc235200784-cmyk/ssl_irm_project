"""
BƯỚC 7: Thí nghiệm tổng hợp cho báo cáo - nhiều seed + ablation.

  main   : 5 phương pháp × nhiều seed -> bảng trung bình ± độ lệch chuẩn
  alpha  : ảnh hưởng của trọng số tương phản α   (SSL + IRM + CL)
  lambda : ảnh hưởng của trọng số phạt IRM λ      (SSL + IRM + CL)
  aug    : ảnh hưởng của color distortion trong SimCLR

Chạy đầy đủ (~40 phút trên CPU 4 nhân):   python step7_experiments.py
Chạy nhanh (1 seed, chỉ bảng chính):      python step7_experiments.py --seeds 0 --groups main
Các lần chạy đã có kết quả sẽ được bỏ qua (dùng --force để chạy lại).
Kết quả: outputs/step7_main.md, outputs/step7_ablation.md, outputs/step7_ablation.png, outputs/step7_summary.json
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import Config
from src.datasets import load_colored_mnist
from src.pipeline import METHODS, run_experiment
from src.trainer import TrainConfig
from src.utils import get_device, save_json

ALPHAS = [0.0, 0.1, 0.3, 1.0]
LAMBDAS = [0.0, 1e2, 1e3, 1e4, TrainConfig.penalty_weight]
DEFAULT_ALPHA = METHODS["ssl_irm_cl"]["train"]["contrastive_weight"]

METRICS = [  # (khóa, tiêu đề cột, hàm lấy giá trị)
    ("train_acc", "Acc train", lambda m: m["summary"]["train_acc"]),
    ("test_e0.5", "Acc test_e0.5", lambda m: m["envs"]["test_e0.5"]["acc"]),
    ("test_e0.9", "Acc test_e0.9", lambda m: m["envs"]["test_e0.9"]["acc"]),
    ("worst", "Acc môi trường xấu nhất", lambda m: m["summary"]["worst_env_acc"]),
    ("ece", "ECE test_e0.9 ↓", lambda m: m["envs"]["test_e0.9"]["ece"]),
]


def aggregate(results: list) -> dict:
    out = {}
    for key, _, fn in METRICS:
        vals = np.array([fn(r["metrics"]) for r in results])
        out[key] = {"mean": float(vals.mean()), "std": float(vals.std()), "values": vals.tolist()}
    return out


def fmt(a: dict, key: str) -> str:
    return f"{a[key]['mean']:.3f} ± {a[key]['std']:.3f}"


def table(rows: list, first_col: str) -> str:
    head = f"| {first_col} | " + " | ".join(t for _, t, _ in METRICS) + " |"
    sep = "|" + "---|" * (len(METRICS) + 1)
    body = [f"| {name} | " + " | ".join(fmt(a, k) for k, _, _ in METRICS) + " |" for name, a in rows]
    return "\n".join([head, sep] + body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--groups", nargs="+", default=["main", "alpha", "lambda", "aug"],
                    choices=["main", "alpha", "lambda", "aug"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    device = get_device()
    splits = load_colored_mnist(cfg.data)
    run = lambda method, name=None, tr=None, ssl=None: [  # noqa: E731
        run_experiment(splits, cfg, method, s, device, run_name=name, train_overrides=tr, ssl_overrides=ssl,
                       force=args.force, verbose=False) for s in args.seeds]

    summary, md = {"seeds": args.seeds}, [f"_Số seed: {len(args.seeds)} ({args.seeds}); giá trị = trung bình ± độ lệch chuẩn._\n"]

    if "main" in args.groups:
        rows = [(spec["label"], aggregate(run(m))) for m, spec in METHODS.items()]
        summary["main"] = {n: a for n, a in rows}
        txt = "# Bảng kết quả chính\n\n" + md[0] + "\n" + table(rows, "Phương pháp") + "\n"
        with open(os.path.join(cfg.output_dir, "step7_main.md"), "w", encoding="utf-8") as f:
            f.write(txt)
        print("\n" + txt)

    abl_md, fig_data = ["# Thí nghiệm ablation (SSL + IRM + CL)\n", md[0]], {}
    if "alpha" in args.groups:
        rows = []
        for a in ALPHAS:
            if a == 0:
                res = run("ssl_irm")
            elif a == DEFAULT_ALPHA:
                res = run("ssl_irm_cl")
            else:
                res = run("ssl_irm_cl", f"ssl_irm_cl_a{a}", {"contrastive_weight": a})
            rows.append((f"α = {a}", aggregate(res)))
        summary["alpha"] = {n: a for n, a in rows}
        fig_data["alpha"] = (ALPHAS, [r[1] for r in rows])
        abl_md += ["\n## Trọng số tương phản α (λ cố định)\n", table(rows, "α")]

    if "lambda" in args.groups:
        rows = []
        for lam in LAMBDAS:
            if lam == TrainConfig.penalty_weight:
                res = run("ssl_irm_cl")
            else:
                res = run("ssl_irm_cl", f"ssl_irm_cl_lam{lam:g}", {"penalty_weight": lam})
            rows.append((f"λ = {lam:g}", aggregate(res)))
        summary["lambda"] = {n: a for n, a in rows}
        fig_data["lambda"] = (LAMBDAS, [r[1] for r in rows])
        abl_md += [f"\n## Trọng số phạt IRM λ (α = {DEFAULT_ALPHA} cố định)\n", table(rows, "λ")]

    if "aug" in args.groups:
        rows = [("SimCLR crop + màu (mặc định)", aggregate(run("ssl_irm_cl"))),
                ("SimCLR chỉ crop", aggregate(run("ssl_irm_cl", "ssl_irm_cl_crop", ssl={"color_aug": False})))]
        summary["aug"] = {n: a for n, a in rows}
        abl_md += ["\n## Tăng cường dữ liệu trong SimCLR\n", table(rows, "Augmentation")]

    if len(abl_md) > 2:
        txt = "\n".join(abl_md) + "\n"
        with open(os.path.join(cfg.output_dir, "step7_ablation.md"), "w", encoding="utf-8") as f:
            f.write(txt)
        print("\n" + txt)

    if fig_data:
        fig, axes = plt.subplots(1, len(fig_data), figsize=(5 * len(fig_data), 3.4))
        axes = np.atleast_1d(axes)
        for ax, (name, (xs, aggs)) in zip(axes, fig_data.items()):
            pos = np.arange(len(xs))
            m = [a["test_e0.9"]["mean"] for a in aggs]
            s = [a["test_e0.9"]["std"] for a in aggs]
            h1 = ax.errorbar(pos, m, yerr=s, marker="o", capsize=3, color="C0", label="Accuracy test_e0.9 (môi trường xấu nhất)")
            for x, v in zip(pos, m):
                ax.annotate(f"{v:.1%}", (x, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="C0")
            ax.axhline(0.75, ls="--", c="gray", lw=0.8)
            ax.text(pos[0], 0.765, "trần 75%", ha="left", fontsize=8, color="gray")
            ax2 = ax.twinx()
            ece = [a["ece"]["mean"] for a in aggs]
            h2, = ax2.plot(pos, ece, "s--", color="C3", label="ECE test_e0.9 (trục phải)")
            ax2.set_ylim(0, max(ece) * 1.25)
            ax2.set_ylabel("ECE", color="C3")
            ax.set_xticks(pos); ax.set_xticklabels([f"{x:g}" for x in xs])
            ax.set_xlabel("α (trọng số tương phản)" if name == "alpha" else "λ (trọng số phạt IRM)")
            ax.set_ylabel("accuracy"); ax.grid(alpha=0.3); ax.set_ylim(0, 0.85)
            ax.legend(handles=[h1, h2], loc="center right", fontsize=8)
        fig.tight_layout()
        path = os.path.join(cfg.output_dir, "step7_ablation.png")
        fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"[plot] Đã lưu {path}")

    save_json(summary, os.path.join(cfg.output_dir, "step7_summary.json"))


if __name__ == "__main__":
    main()
