"""Bước 1 - Chia dữ liệu CIFAR-10-LT (tỷ lệ 10:1, seed 42) và kiểm tra.

Đầu ra:
  splits/cifar10_lt_r10_seed42.json   danh sách chỉ số ảnh train/val (theo tập train gốc của torchvision)
  outputs/step1_split_table.md        bảng số ảnh từng lớp
  outputs/step1_class_distribution.png

Chạy:  python step1_split_data.py
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import (CLASSES, CLASSES_VI, DEFAULT_SPLIT, FEW_CLASSES, GROUP_NAMES_VI, class_group,
                      load_cifar10, long_tail_counts, make_split, save_split)
from src.utils import ensure_dir


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ratio", type=float, default=10.0, help="tỷ lệ lớp nhiều nhất / ít nhất")
    p.add_argument("--val-per-class", type=int, default=500)
    p.add_argument("--out", default=DEFAULT_SPLIT)
    p.add_argument("--fake-data", action="store_true", help="dùng dữ liệu giả để kiểm tra mã (không cần mạng)")
    args = p.parse_args()

    base = load_cifar10(args.data_root, train=True, fake=args.fake_data)
    test = load_cifar10(args.data_root, train=False, fake=args.fake_data)
    targets = np.asarray(base.targets)
    n_max = int(np.bincount(targets).min()) - args.val_per_class        # 5000 - 500 = 4500
    counts = long_tail_counts(n_max=n_max, ratio=args.ratio)
    split = make_split(targets, seed=args.seed, val_per_class=args.val_per_class, counts=counts,
                       imbalance_ratio=args.ratio)
    if args.fake_data:
        split["dataset"] = "FAKE (chỉ để kiểm tra mã)"
    save_split(split, args.out)

    # ---- Kiểm tra ----
    tr, va = np.asarray(split["train_idx"]), np.asarray(split["val_idx"])
    assert len(np.intersect1d(tr, va)) == 0, "Tập huấn luyện và tập xác thực bị trùng ảnh!"
    assert len(np.unique(tr)) == len(tr) and len(np.unique(va)) == len(va)
    assert np.array_equal(np.bincount(targets[tr], minlength=10), counts)
    assert np.all(np.bincount(targets[va], minlength=10) == args.val_per_class)
    total = int(sum(counts))
    few = int(sum(counts[c] for c in FEW_CLASSES))

    # ---- Bảng ----
    ensure_dir("outputs")
    lines = ["| Mã | Lớp | Ảnh huấn luyện | Tỷ trọng | Ảnh xác thực | Nhóm theo dõi |",
             "|---|---|---:|---:|---:|---|"]
    for c in range(10):
        lines.append(f"| {c} | {CLASSES_VI[c]} ({CLASSES[c]}) | {counts[c]:,} | {100 * counts[c] / total:.2f}% "
                     f"| {args.val_per_class} | {GROUP_NAMES_VI[class_group(c)]} |")
    lines.append(f"| | **Tổng** | **{total:,}** | 100.00% | **{args.val_per_class * 10:,}** | |")
    table = "\n".join(lines)
    summary = (f"\nSeed {args.seed}, tỷ lệ {args.ratio:g}:1. Tập kiểm thử chuẩn: {len(test.targets):,} ảnh.\n"
               f"Ba lớp ít ảnh (ngựa, tàu thủy, xe tải): {few:,} ảnh = {100 * few / total:.2f}% tập huấn luyện.\n")
    with open("outputs/step1_split_table.md", "w", encoding="utf-8") as f:
        f.write(table + "\n" + summary)
    print(table)
    print(summary)
    print(f"Đã lưu danh sách chỉ số ảnh vào {args.out}")

    # ---- Biểu đồ ----
    colors = {"many": "#2a6fb0", "medium": "#8fb3d9", "few": "#d9534f"}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(range(10), counts, color=[colors[class_group(c)] for c in range(10)])
    ax.bar_label(bars, labels=[f"{c:,}" for c in counts], fontsize=8)
    ax.set_xticks(range(10), [CLASSES_VI[c] for c in range(10)], rotation=30, ha="right")
    ax.set_ylabel("Số ảnh huấn luyện")
    ax.set_title(f"CIFAR-10-LT (tỷ lệ {args.ratio:g}:1, {total:,} ảnh)")
    for g, col in colors.items():
        ax.bar(0, 0, color=col, label=GROUP_NAMES_VI[g])
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("outputs/step1_class_distribution.png", dpi=150)
    print("Đã lưu outputs/step1_split_table.md và outputs/step1_class_distribution.png")


if __name__ == "__main__":
    main()
