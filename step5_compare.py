"""Bước 5 - Đối chiếu kết quả hai cách chọn mẫu âm.

Đọc mọi runs/*/metrics.json (do step4_evaluate.py tạo), ghép các cặp cùng seed và xuất:
  outputs/step5_results.md         bảng từng lần chạy, trung bình ± độ lệch chuẩn, chênh lệch theo cặp,
                                   recall từng lớp, tỷ lệ mẫu âm cùng lớp
  outputs/step5_results.csv        số liệu từng lần chạy
  outputs/step5_per_class_recall.png
  outputs/step5_train_curves.png   loss và tỷ lệ mẫu âm cùng lớp theo vòng

Chạy:  python step5_compare.py
"""
import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from src.data import CLASSES_VI, FEW_CLASSES
from src.utils import ensure_dir, load_json, read_csv

NAMES = {"random": "Ngẫu nhiên (32 mẫu)", "adaptive": "Thích nghi (32 mẫu)"}
COLORS = {"random": "#7f8c8d", "adaptive": "#2a6fb0"}


def pct(x):
    return f"{100 * x:.2f}"


def mean_std(values):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return "–"
    if len(v) == 1:
        return f"{100 * v[0]:.2f}"
    return f"{100 * v.mean():.2f} ± {100 * v.std(ddof=1):.2f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="outputs")
    args = p.parse_args()
    ensure_dir(args.out)

    runs = []
    for path in sorted(glob.glob(os.path.join(args.runs_dir, "*", "metrics.json"))):
        m = load_json(path)
        m["dir"] = os.path.dirname(path)
        runs.append(m)
    if not runs:
        raise SystemExit(f"Không tìm thấy {args.runs_dir}/*/metrics.json. Hãy chạy step4_train.py và step4_evaluate.py trước.")
    runs.sort(key=lambda r: (r["seed"], r["negatives"] != "random"))
    by_cfg = {k: [r for r in runs if r["negatives"] == k] for k in NAMES}

    md = ["# Bước 5. Đối chiếu kết quả hai cách chọn mẫu âm\n"]
    n_info = runs[0]
    md.append(f"Tập huấn luyện {n_info['num_train']:,} ảnh, tập xác thực {n_info['num_val']:,} ảnh, "
              f"tập kiểm thử {n_info['num_test']:,} ảnh. Số liệu tính bằng %.\n")

    # ---- Bảng 1: từng lần chạy ----
    md.append("## 1. Từng lần chạy\n")
    md.append("| Cách chọn mẫu âm | Seed | Macro-F1 | Recall TB 3 lớp ít ảnh | Accuracy | Vòng phân loại được chọn | Macro-F1 xác thực |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    rows_csv = []
    for r in runs:
        t = r["test"]
        md.append(f"| {NAMES[r['negatives']]} | {r['seed']} | {pct(t['macro_f1'])} | {pct(t['few_recall_mean'])} | "
                  f"{pct(t['accuracy'])} | {r['linear']['epoch']} | {pct(r['linear']['val_macro_f1'])} |")
        row = {"negatives": r["negatives"], "seed": r["seed"], "macro_f1": t["macro_f1"],
               "few_recall_mean": t["few_recall_mean"], "accuracy": t["accuracy"],
               "best_linear_epoch": r["linear"]["epoch"], "val_macro_f1": r["linear"]["val_macro_f1"]}
        row.update({f"recall_{c}": t["recall_per_class"][c] for c in range(10)})
        rows_csv.append(row)
    with open(os.path.join(args.out, "step5_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    # ---- Bảng 2: trung bình ----
    md.append("\n## 2. Trung bình (± độ lệch chuẩn giữa các seed)\n")
    md.append("| Cách chọn mẫu âm | Số lần chạy | Macro-F1 | Recall TB 3 lớp ít ảnh | Accuracy |")
    md.append("|---|---:|---:|---:|---:|")
    for k, rs in by_cfg.items():
        if rs:
            md.append(f"| {NAMES[k]} | {len(rs)} | {mean_std([r['test']['macro_f1'] for r in rs])} | "
                      f"{mean_std([r['test']['few_recall_mean'] for r in rs])} | "
                      f"{mean_std([r['test']['accuracy'] for r in rs])} |")

    # ---- Bảng 3: chênh lệch theo cặp ----
    rand = {r["seed"]: r for r in by_cfg["random"]}
    adap = {r["seed"]: r for r in by_cfg["adaptive"]}
    seeds = sorted(set(rand) & set(adap))
    if seeds:
        md.append("\n## 3. Chênh lệch theo cặp (thích nghi − ngẫu nhiên, điểm phần trăm)\n")
        md.append("| Seed | Δ Macro-F1 | Δ Recall TB 3 lớp ít ảnh | Δ Accuracy |")
        md.append("|---:|---:|---:|---:|")
        d_f1, d_few, d_acc = [], [], []
        for s in seeds:
            a, b = adap[s]["test"], rand[s]["test"]
            d_f1.append(a["macro_f1"] - b["macro_f1"])
            d_few.append(a["few_recall_mean"] - b["few_recall_mean"])
            d_acc.append(a["accuracy"] - b["accuracy"])
            md.append(f"| {s} | {100 * d_f1[-1]:+.2f} | {100 * d_few[-1]:+.2f} | {100 * d_acc[-1]:+.2f} |")
        md.append(f"| **TB** | **{100 * np.mean(d_f1):+.2f}** | **{100 * np.mean(d_few):+.2f}** | **{100 * np.mean(d_acc):+.2f}** |")
        md.append(f"\nCách thích nghi có Macro-F1 cao hơn ở {sum(d > 0 for d in d_f1)}/{len(seeds)} cặp và recall "
                  f"3 lớp ít ảnh cao hơn ở {sum(d > 0 for d in d_few)}/{len(seeds)} cặp.")

    # ---- Bảng 4: recall từng lớp ----
    md.append("\n## 4. Recall từng lớp trên tập kiểm thử (trung bình các seed)\n")
    md.append("| Lớp | Ảnh huấn luyện | " + " | ".join(NAMES[k] for k in NAMES if by_cfg[k]) + " |")
    md.append("|---|---:|" + "---:|" * sum(1 for k in NAMES if by_cfg[k]))
    counts = None
    split_path = load_json(os.path.join(runs[0]["dir"], "config.json"))["args"].get("split")
    if split_path and os.path.exists(split_path):
        counts = load_json(split_path)["train_counts"]
    rec = {k: np.mean([r["test"]["recall_per_class"] for r in rs], axis=0) for k, rs in by_cfg.items() if rs}
    for c in range(10):
        name = CLASSES_VI[c] + (" *(ít ảnh)*" if c in FEW_CLASSES else "")
        md.append(f"| {name} | {counts[c]:,} | " if counts else f"| {name} | – | ")
        md[-1] += " | ".join(pct(rec[k][c]) for k in rec) + " |"

    # ---- Bảng 5: tỷ lệ mẫu âm cùng lớp ----
    ana = [r for r in runs if "negatives_analysis" in r]
    if ana:
        md.append("\n## 5. Tỷ lệ mẫu âm thực ra cùng lớp với anchor (đo bằng nhãn, mô hình cuối)\n")
        md.append("| Mô hình (đã huấn luyện bằng) | Seed | 126 ứng viên | 32 ngẫu nhiên | 32 thích nghi | 13 bị bỏ | 16 giống nhất | 16 ngẫu nhiên |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in ana:
            a = r["negatives_analysis"]
            md.append(f"| {NAMES[r['negatives']]} | {r['seed']} | {pct(a['random']['same_class_candidates'])} | "
                      f"{pct(a['random']['same_class_selected'])} | {pct(a['adaptive']['same_class_selected'])} | "
                      f"{pct(a['adaptive']['same_class_dropped'])} | {pct(a['adaptive']['same_class_hard'])} | "
                      f"{pct(a['adaptive']['same_class_random'])} |")
        md.append("\nCột '32 ngẫu nhiên' và '32 thích nghi' áp dụng hai cách chọn lên CÙNG các lô và CÙNG mô hình cuối.")

    out_md = os.path.join(args.out, "step5_results.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))

    # ---- Hình: recall từng lớp ----
    fig, ax = plt.subplots(figsize=(9, 3.8))
    keys = list(rec)
    wbar = 0.8 / len(keys)
    for i, k in enumerate(keys):
        x = np.arange(10) + (i - (len(keys) - 1) / 2) * wbar
        ax.bar(x, 100 * rec[k], wbar, label=NAMES[k], color=COLORS[k])
    ax.axvspan(FEW_CLASSES[0] - 0.5, FEW_CLASSES[-1] + 0.5, color="#d9534f", alpha=0.08, label="3 lớp ít ảnh")
    ax.set_xticks(range(10), CLASSES_VI, rotation=30, ha="right")
    ax.set_ylabel("Recall trên tập kiểm thử (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "step5_per_class_recall.png"), dpi=150)
    plt.close(fig)

    # ---- Hình: đường cong huấn luyện ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for r in runs:
        log_path = os.path.join(r["dir"], "train_log.csv")
        if not os.path.exists(log_path):
            continue
        log = read_csv(log_path)
        ep = [int(x["epoch"]) for x in log]
        style = dict(color=COLORS[r["negatives"]], alpha=0.85, lw=1.4,
                     ls="-" if r["seed"] == runs[0]["seed"] else "--")
        lab = f"{NAMES[r['negatives']]}, seed {r['seed']}"
        axes[0].plot(ep, [float(x["loss"]) for x in log], label=lab, **style)
        axes[1].plot(ep, [100 * float(x["same_class_selected"]) for x in log], label=lab, **style)
    warm = [load_json(os.path.join(r["dir"], "config.json")).get("warmup_epochs") for r in by_cfg["adaptive"]]
    warm = [w for w in warm if w]
    for ax in axes:
        if warm:
            ax.axvline(warm[0] + 0.5, color="#999999", ls=":", lw=1)
            ax.text(warm[0] + 0.5, 1.0, " hết khởi động", transform=ax.get_xaxis_transform(), fontsize=7,
                    color="#666666", va="top")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_title("Hàm mất mát NT-Xent (32 mẫu âm)")
    axes[1].set_title("Tỷ lệ mẫu âm được chọn cùng lớp với anchor")
    axes[1].set_ylabel("%")
    for ax in axes:
        ax.set_xlabel("Vòng huấn luyện")
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "step5_train_curves.png"), dpi=150)
    plt.close(fig)
    print(f"\nĐã lưu {out_md}, step5_results.csv, step5_per_class_recall.png, step5_train_curves.png vào {args.out}/")


if __name__ == "__main__":
    main()
