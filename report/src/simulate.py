"""Mô phỏng: hai cách chọn mẫu âm (dùng CHÍNH hàm trong src/negatives.py) trên không gian nhúng tổng hợp.

Mỗi lớp c có một vector "nguyên mẫu" mu_c trên mặt cầu 128 chiều. Các cặp lớp dễ nhầm trong CIFAR-10
(máy bay-tàu thủy, ô tô-xe tải, hươu-ngựa, mèo-chó, chim-ếch) được cho gần nhau hơn.
Ảnh lớp c có nhúng e = normalize(mu_c + sigma * xi); hai phiên bản = normalize(e + 0.25 * nu).
sigma nhỏ ~ biểu diễn đã tách lớp tốt; sigma lớn ~ biểu diễn gần như ngẫu nhiên.
Mỗi lô 64 ảnh được rút theo phân phối CIFAR-10-LT. Đo tỷ lệ mẫu âm cùng lớp theo nhóm anchor.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO = os.environ.get("REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, REPO)
from src.losses import similarity_parts           # noqa: E402
from src.negatives import select_adaptive, select_random   # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "figures")
COUNTS = np.array([4500, 3480, 2700, 2090, 1620, 1250, 970, 750, 580, 450])
P = COUNTS / COUNTS.sum()
GROUPS = {"many": [0, 1, 2], "medium": [3, 4, 5, 6], "few": [7, 8, 9]}
PAIRS = [(0, 8), (1, 9), (4, 7), (3, 5), (2, 6)]
D, B, BATCHES = 128, 64, 400
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def prototypes(gen, share=0.55):
    u = F.normalize(torch.randn(10, D, generator=gen), dim=1)
    mu = u.clone()
    for a, b in PAIRS:
        g = F.normalize(torch.randn(D, generator=gen), dim=0)
        mu[a] = F.normalize(share * g + (1 - share) * u[a], dim=0)
        mu[b] = F.normalize(share * g + (1 - share) * u[b], dim=0)
    return mu


def run(sigma, seed=0):
    gen = torch.Generator().manual_seed(seed)
    mu = prototypes(gen)
    sums = {}

    def add(key, num, den):
        n0, d0 = sums.get(key, (0.0, 0.0))
        sums[key] = (n0 + float(num), d0 + float(den))

    for _ in range(BATCHES):
        y = torch.multinomial(torch.tensor(P, dtype=torch.float), B, replacement=True, generator=gen)
        e = F.normalize(mu[y] + sigma * torch.randn(B, D, generator=gen) / np.sqrt(D), dim=1)
        z1 = F.normalize(e + 0.25 * torch.randn(B, D, generator=gen) / np.sqrt(D), dim=1)
        z2 = F.normalize(e + 0.25 * torch.randn(B, D, generator=gen) / np.sqrt(D), dim=1)
        _, cand_sim, cand_idx = similarity_parts(z1, z2)
        labels = torch.cat([y, y])
        same = labels[cand_idx] == labels[:, None]
        n, m = cand_sim.shape
        sel_r = select_random(n, m, 32, generator=gen)
        sel_a, parts = select_adaptive(cand_sim, 32, 0.10, 16, generator=gen, return_parts=True)
        subsets = {"cand": torch.arange(m).expand(n, m), "random32": sel_r, "adaptive32": sel_a,
                   "dropped13": parts["dropped"], "hard16": parts["hard"], "rand16": parts["random"]}
        for g, cls in GROUPS.items():
            rows = torch.isin(labels, torch.tensor(cls))
            if not rows.any():
                continue
            for k, idx in subsets.items():
                s = same.gather(1, idx)[rows].float()
                add(f"{g}/{k}", s.sum(), s.numel())
        # chất lượng biểu diễn: tỷ lệ láng giềng gần nhất (trong ứng viên) cùng lớp
        nn_same = same.gather(1, cand_sim.argmax(1, keepdim=True)).float()
        add("nn_acc", nn_same.sum(), nn_same.numel())
    return {k: v[0] / v[1] for k, v in sums.items()}


def main():
    sigmas = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
    res = {s: run(s) for s in sigmas}
    with open(os.path.join(OUT, "simulation.json"), "w") as f:
        json.dump({str(k): v for k, v in res.items()}, f, indent=1)

    # ---- Hình 5.2: tỷ lệ mẫu âm cùng lớp theo sigma, tách theo nhóm anchor ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    names = {"many": "Anchor thuộc lớp nhiều ảnh", "medium": "Anchor thuộc lớp trung gian", "few": "Anchor thuộc lớp ít ảnh"}
    styles = {"random32": ("#7F7F7F", "-", "32 ngẫu nhiên"), "adaptive32": ("#2E75B6", "-", "32 thích nghi"),
              "dropped13": ("#404040", ":", "13 bị bỏ"), "hard16": ("#1F3864", "--", "16 khó")}
    nn = [100 * res[s]["nn_acc"] for s in sigmas]
    for ax, g in zip(axes, GROUPS):
        for k, (c, ls, lab) in styles.items():
            ax.plot(nn, [100 * res[s][f"{g}/{k}"] for s in sigmas], color=c, ls=ls, marker="o", ms=3, lw=1.6, label=lab)
        ax.set_title(names[g], fontsize=10)
        ax.set_xlabel("Chất lượng biểu diễn: % láng giềng\ngần nhất cùng lớp")
        ax.invert_xaxis()
    axes[0].set_ylabel("% mẫu âm thực ra cùng lớp")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_5_2_sim_rates.png"))
    plt.close(fig)

    # ---- Hình 5.3: thành phần 32 mẫu âm ở một mức biểu diễn khá tốt ----
    s_ref = 1.0
    r = res[s_ref]
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    labels, same_vals = [], []
    for g, gname in [("many", "Nhiều ảnh"), ("medium", "Trung gian"), ("few", "Ít ảnh")]:
        for k, kname in [("random32", "ngẫu nhiên"), ("adaptive32", "thích nghi")]:
            labels.append(f"{gname}\n{kname}")
            same_vals.append(32 * r[f"{g}/{k}"])
    same_vals = np.array(same_vals)
    x = np.arange(len(labels))
    ax.bar(x, same_vals, color=["#C0504D"] * len(x), label="cùng lớp (âm giả)")
    ax.bar(x, 32 - same_vals, bottom=same_vals, color=["#BFBFBF", "#BDD7EE"] * 3, label="khác lớp (âm thật)")
    for i, v in enumerate(same_vals):
        ax.text(i, v + 0.4, f"{v:.1f}", ha="center", fontsize=8, color="#C0504D", fontweight="bold")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Số mẫu âm (trên 32)")
    ax.set_ylim(0, 34)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_5_3_sim_composition.png"))
    plt.close(fig)

    print("sigma | nn_acc | many: cand r32 a32 drop13 hard16 | few: cand r32 a32 drop13 hard16")
    for s in sigmas:
        r = res[s]
        print(f"{s:4.1f} | {100 * r['nn_acc']:5.1f} | " + " ".join(f"{100 * r['many/' + k]:5.1f}" for k in ["cand", "random32", "adaptive32", "dropped13", "hard16"])
              + " | " + " ".join(f"{100 * r['few/' + k]:5.1f}" for k in ["cand", "random32", "adaptive32", "dropped13", "hard16"]))


if __name__ == "__main__":
    main()
