"""Vẽ các hình minh hoạ / phân tích cho báo cáo (không dùng kết quả CIFAR-10 chưa có)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

OUT = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})

NAVY, BLUE, LIGHT, GREY, RED, GREEN, ORANGE = "#1F3864", "#2E75B6", "#BDD7EE", "#7F7F7F", "#C0504D", "#70AD47", "#ED7D31"
CLASSES_VI = ["Máy bay", "Ô tô", "Chim", "Mèo", "Hươu", "Chó", "Ếch", "Ngựa", "Tàu thủy", "Xe tải"]
COUNTS = np.array([4500, 3480, 2700, 2090, 1620, 1250, 970, 750, 580, 450])
GROUP_COL = [BLUE] * 3 + [LIGHT] * 4 + [RED] * 3
P = COUNTS / COUNTS.sum()


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("  ", name)


def box(ax, x, y, w, h, text, fc="#EAF2FA", ec=NAVY, fs=9, bold=False, tc="black", r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.005,rounding_size={r}", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.4, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, color=color, lw=lw, linestyle=ls))


# ---------------------------------------------------------------- Hình 1.1
def fig_distribution():
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(range(10), COUNTS, color=GROUP_COL, edgecolor="white")
    ax.bar_label(bars, labels=[f"{c:,}".replace(",", ".") for c in COUNTS], fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(range(10), 100 * np.cumsum(P), color=NAVY, marker="o", ms=3, lw=1.2)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Tỷ lệ tích luỹ (%)", color=NAVY)
    ax2.spines["top"].set_visible(False)
    ax.set_xticks(range(10), CLASSES_VI, rotation=30, ha="right")
    ax.set_ylabel("Số ảnh huấn luyện")
    for col, lab in [(BLUE, "Nhiều ảnh"), (LIGHT, "Trung gian"), (RED, "Ít ảnh")]:
        ax.bar(0, 0, color=col, label=lab)
    ax.legend(frameon=False, loc="center right")
    ax.set_title("CIFAR-10-LT: 18.390 ảnh, lớp nhiều nhất gấp 10 lần lớp ít nhất", fontsize=10)
    save(fig, "fig_1_1_distribution.png")


# ---------------------------------------------------------------- Hình 2.1
def fig_contrastive_sphere():
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.add_patch(Circle((0, 0), 1, fill=False, ec=GREY, lw=1, ls="--"))
    def pt(deg):
        return np.cos(np.radians(deg)), np.sin(np.radians(deg))
    a, p = pt(80), pt(98)
    fn = pt(120)
    negs = [pt(d) for d in (200, 235, 280, 320, 350, 20)]
    ax.scatter(*a, s=140, color=NAVY, zorder=5); ax.text(a[0] + 0.05, a[1] + 0.07, "anchor $z_i$", fontsize=9, color=NAVY)
    ax.scatter(*p, s=140, color=GREEN, zorder=5); ax.text(p[0] - 0.42, p[1] + 0.08, "dương $z_j$", fontsize=9, color=GREEN)
    ax.scatter(*fn, s=120, color=ORANGE, zorder=5)
    ax.text(fn[0] - 0.95, fn[1] + 0.02, "âm giả (cùng lớp)", fontsize=9, color=ORANGE)
    for n in negs:
        ax.scatter(*n, s=90, color=RED, zorder=5)
    ax.text(0.55, -1.12, "mẫu âm (lớp khác)", fontsize=9, color=RED)
    arrow(ax, p[0] * 0.92, p[1] * 0.92, a[0] * 0.95, a[1] * 0.95, color=GREEN, lw=1.8)
    for n in negs:
        arrow(ax, n[0] * 0.97, n[1] * 0.97, n[0] * 0.97 + 0.18 * (n[0] - a[0]), n[1] * 0.97 + 0.18 * (n[1] - a[1]), color=RED, lw=1.1)
    arrow(ax, fn[0] * 0.97, fn[1] * 0.97, fn[0] + 0.2 * (fn[0] - a[0]), fn[1] + 0.2 * (fn[1] - a[1]), color=ORANGE, lw=1.4, ls="--")
    ax.text(0.05, 0.05, "kéo cặp dương lại gần\nđẩy mẫu âm ra xa", ha="center", fontsize=9, color=GREY)
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.2, 1.3); ax.set_aspect("equal"); ax.axis("off")
    save(fig, "fig_2_1_contrastive.png")


# ---------------------------------------------------------------- Hình 2.2
def fig_simclr():
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.4); ax.axis("off")
    box(ax, 0.1, 1.7, 1.2, 1.0, "Ảnh $x$", fc="#F2F2F2", fs=10, bold=True)
    for y, lab in [(3.0, "$t \\sim \\mathcal{T}$"), (0.5, "$t' \\sim \\mathcal{T}$")]:
        arrow(ax, 1.3, 2.2, 2.1, y + 0.45)
        box(ax, 2.1, y, 1.4, 0.9, f"Phiên bản\n{'$\\tilde{x}_i$' if y > 2 else '$\\tilde{x}_j$'}", fc="#EAF2FA")
        ax.text(1.55, y + 0.95 if y > 2 else y - 0.2, lab, fontsize=9, color=GREY)
        arrow(ax, 3.5, y + 0.45, 4.1, y + 0.45)
        box(ax, 4.1, y, 1.5, 0.9, "Bộ mã hoá $f(\\cdot)$\nResNet-18", fc=LIGHT)
        arrow(ax, 5.6, y + 0.45, 6.2, y + 0.45)
        ax.text(5.9, y + 0.6, "$h$", fontsize=10, ha="center")
        box(ax, 6.2, y, 1.4, 0.9, "Đầu chiếu $g(\\cdot)$\nMLP", fc=LIGHT)
        arrow(ax, 7.6, y + 0.45, 8.1, y + 0.45)
        ax.text(7.85, y + 0.6, "$z$", fontsize=10, ha="center")
    box(ax, 8.1, 1.0, 1.8, 2.4, "So sánh\n$z_i$ với $z_j$\nvà các mẫu âm\n(NT-Xent)", fc="#FFF2CC", ec="#BF8F00")
    ax.annotate("", xy=(4.85, 1.45), xytext=(4.85, 2.95), arrowprops=dict(arrowstyle="<->", color=GREY, ls="--"))
    ax.text(4.95, 2.2, "chia sẻ\ntrọng số", fontsize=8, color=GREY)
    ax.text(5.0, 4.25, "Sau huấn luyện: giữ $f(\\cdot)$, bỏ $g(\\cdot)$; dùng $h$ cho bài toán phân loại", ha="center", fontsize=9, color=NAVY)
    save(fig, "fig_2_2_simclr.png")


# ---------------------------------------------------------------- Hình 2.3
def fig_temperature():
    s = np.linspace(-0.6, 0.95, 126)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for tau, col in [(0.1, RED), (0.2, ORANGE), (0.5, BLUE), (1.0, GREY)]:
        w = np.exp(s / tau); w = w / w.sum()
        axes[0].plot(s, 100 * w, color=col, lw=1.8, label=f"τ = {tau}")
        top = np.sort(w)[::-1]
        axes[1].plot(np.arange(1, 127), 100 * np.cumsum(top), color=col, lw=1.8, label=f"τ = {tau}")
    axes[0].set_xlabel("Độ tương đồng cosine với anchor $s_{i,k}$")
    axes[0].set_ylabel("Tỷ trọng gradient của mẫu âm (%)")
    axes[0].set_title("Mẫu âm càng giống càng nhận gradient lớn", fontsize=10)
    axes[1].set_xlabel("Số mẫu âm giống nhất được tính")
    axes[1].set_ylabel("Tỷ trọng gradient tích luỹ (%)")
    axes[1].axvline(32, color=GREY, ls=":", lw=1); axes[1].text(34, 8, "32", color=GREY, fontsize=8)
    axes[1].set_title("Mức tập trung vào một nhóm nhỏ mẫu âm", fontsize=10)
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "fig_2_3_temperature.png")


# ---------------------------------------------------------------- Hình 2.4
def fig_residual():
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.set_xlim(0, 7.4); ax.set_ylim(0, 8.4); ax.axis("off")
    box(ax, 1.5, 7.2, 3.0, 0.7, "$x$", fc="#F2F2F2", fs=11)
    arrow(ax, 3, 7.2, 3, 6.6)
    box(ax, 1.5, 5.9, 3.0, 0.7, "Conv 3×3, BN, ReLU", fc=LIGHT)
    arrow(ax, 3, 5.9, 3, 5.3)
    box(ax, 1.5, 4.6, 3.0, 0.7, "Conv 3×3, BN", fc=LIGHT)
    arrow(ax, 3, 4.6, 3, 3.75)
    ax.add_patch(Circle((3, 3.45), 0.3, fc="white", ec=NAVY, lw=1.4)); ax.text(3, 3.45, "+", ha="center", va="center", fontsize=14)
    ax.plot([4.5, 5.2, 5.2], [7.55, 7.55, 3.45], color=GREEN, lw=1.5)
    arrow(ax, 5.2, 3.45, 3.3, 3.45, color=GREEN, lw=1.5)
    ax.text(5.35, 5.5, "lối tắt\n(identity, hoặc\nConv 1×1 khi\nđổi kích thước)", fontsize=8, color=GREEN, va="center")
    arrow(ax, 3, 3.15, 3, 2.5)
    box(ax, 1.5, 1.8, 3.0, 0.7, "ReLU", fc=LIGHT)
    arrow(ax, 3, 1.8, 3, 1.2)
    box(ax, 1.5, 0.5, 3.0, 0.7, "$F(x) + x$", fc="#F2F2F2", fs=11)
    save(fig, "fig_2_4_residual.png")


# ---------------------------------------------------------------- Hình 3.1
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(9, 3.9))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.2); ax.axis("off")
    box(ax, 0.1, 2.0, 1.9, 1.3, "CIFAR-10\n50.000 ảnh train\n10.000 ảnh test", fc="#F2F2F2")
    arrow(ax, 2.0, 2.65, 2.5, 2.65)
    box(ax, 2.5, 2.0, 1.9, 1.3, "Bước 1\nChia dữ liệu\nLT 10:1, seed 42", fc="#EAF2FA")
    arrow(ax, 4.4, 2.9, 5.0, 3.7); arrow(ax, 4.4, 2.4, 5.0, 1.6)
    box(ax, 5.0, 3.2, 2.4, 1.3, "Bước 2–4\nSimCLR, 100 vòng\nChọn NGẪU NHIÊN 32", fc=LIGHT)
    box(ax, 5.0, 0.8, 2.4, 1.3, "Bước 2–4\nSimCLR, 100 vòng\nChọn THÍCH NGHI 32", fc=BLUE, tc="white")
    ax.text(6.2, 2.62, "cùng seed: cùng ảnh, cùng\ntrọng số đầu, cùng biến đổi", ha="center", va="center", fontsize=8, color=GREY)
    for y in (3.85, 1.45):
        arrow(ax, 7.4, y, 8.0, y)
        box(ax, 8.0, y - 0.55, 2.0, 1.1, "Đánh giá\ntuyến tính\n512 → 10, 30 vòng", fc="#EEF5E9", ec="#548235", fs=8.5)
        arrow(ax, 10.0, y, 10.3, 2.65 + (0.3 if y > 2 else -0.3))
    box(ax, 10.3, 2.0, 1.6, 1.3, "Bước 5\nĐối chiếu\ntheo cặp", fc="#FFF2CC", ec="#BF8F00")
    ax.text(6.0, 0.25, "Lặp lại với seed 0, 1, 2 (tối đa 3 cặp)", ha="center", fontsize=9, color=NAVY)
    save(fig, "fig_3_1_pipeline.png")


# ---------------------------------------------------------------- Hình 3.2
def fig_split():
    fig, ax = plt.subplots(figsize=(9.4, 3.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 4.2); ax.axis("off")
    box(ax, 0.1, 1.5, 2.4, 1.3, "Tập train gốc\n50.000 ảnh\n(5.000 ảnh/lớp)", fc="#F2F2F2")
    arrow(ax, 2.5, 2.4, 3.3, 3.1); arrow(ax, 2.5, 1.9, 3.3, 1.2)
    box(ax, 3.3, 2.6, 2.9, 1.2, "Tập xác thực\n5.000 ảnh\n500 ảnh/lớp, cân bằng", fc="#EEF5E9", ec="#548235", fs=8.5)
    box(ax, 3.3, 0.5, 2.9, 1.2, "Phần còn lại\n45.000 ảnh\n(4.500 ảnh/lớp)", fc="#F2F2F2")
    arrow(ax, 6.2, 1.1, 6.8, 1.1)
    box(ax, 6.8, 0.5, 2.9, 1.2, "Tập huấn luyện LT\n18.390 ảnh\n4.500 → 450 ảnh/lớp", fc=LIGHT)
    box(ax, 10.2, 1.5, 2.7, 1.3, "Tập kiểm thử chuẩn\n10.000 ảnh\n(chấm 1 lần)", fc="#FFF2CC", ec="#BF8F00")
    ax.text(8.25, 2.4, "n_c = 4500 · 10^(−c/9)\nlàm tròn đến hàng chục", ha="center", fontsize=8.5, color=NAVY)
    ax.text(4.6, 0.15, "xáo trộn trong từng lớp với seed 42", ha="center", fontsize=8, color=GREY)
    save(fig, "fig_3_2_split.png")


# ---------------------------------------------------------------- Hình 3.3
def fig_resnet():
    fig, ax = plt.subplots(figsize=(9.2, 2.9))
    ax.set_xlim(0, 13.2); ax.set_ylim(0, 3.4); ax.axis("off")
    stages = [("Ảnh\n3×32×32", "#F2F2F2"), ("Conv 3×3, 64\nBN, ReLU\n64×32×32", LIGHT),
              ("layer1\n2 khối, 64\n64×32×32", LIGHT), ("layer2\n2 khối, 128\n128×16×16", LIGHT),
              ("layer3\n2 khối, 256\n256×8×8", LIGHT), ("layer4\n2 khối, 512\n512×4×4", LIGHT),
              ("Global\nAvgPool\n512", "#EAF2FA"), ("Đầu chiếu\nMLP 512→\n512→128, L2", "#FFF2CC")]
    x = 0.05
    for i, (t, c) in enumerate(stages):
        w = 1.5
        box(ax, x, 0.9, w, 1.6, t, fc=c, fs=8)
        if i < len(stages) - 1:
            arrow(ax, x + w, 1.7, x + w + 0.15, 1.7)
        x += w + 0.15
    ax.text(5.0, 3.0, "Bộ mã hoá f(·): 11.168.832 tham số → h ∈ ℝ⁵¹²", ha="center", fontsize=9, color=NAVY)
    ax.text(12.0, 3.0, "Đầu chiếu g(·)", ha="center", fontsize=9, color="#7F6000")
    ax.text(6.5, 0.4, "Khác ResNet-18 gốc: conv đầu 3×3 bước 1 (thay 7×7 bước 2), bỏ max-pool, bỏ lớp fc", ha="center", fontsize=8, color=GREY)
    save(fig, "fig_3_3_resnet.png")


# ---------------------------------------------------------------- Hình 3.4
def fig_sim_matrix():
    B = 4
    n = 2 * B
    M = np.full((n, n), 2.0)       # 2 = ứng viên âm
    for i in range(n):
        M[i, i] = 0                  # chính nó
        M[i, (i + B) % n] = 1        # cặp dương
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#404040", GREEN, "#DDEBF7"])
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.imshow(M, cmap=cmap, vmin=0, vmax=2)
    lab = [f"$\\tilde{{x}}_{{{k + 1}}}$" for k in range(B)] + [f"$\\tilde{{x}}'_{{{k + 1}}}$" for k in range(B)]
    ax.set_xticks(range(n), lab); ax.set_yticks(range(n), lab)
    ax.add_patch(plt.Rectangle((-0.5, 0.5), n, 1, fill=False, ec=RED, lw=2))
    ax.axhline(B - 0.5, color="white", lw=2); ax.axvline(B - 0.5, color="white", lw=2)
    ax.set_title("Ma trận S = Z·Zᵀ (ví dụ B = 4 → 2B = 8 phiên bản)", fontsize=9)
    for c, t in [("#404040", "chính nó (loại)"), (GREEN, "cặp dương"), ("#DDEBF7", "ứng viên âm (2B − 2)")]:
        ax.scatter([], [], marker="s", s=60, color=c, label=t)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3)
    ax.spines[:].set_visible(False)
    save(fig, "fig_3_4_matrix.png")


# ---------------------------------------------------------------- Hình 3.5
def fig_adaptive():
    rng = np.random.RandomState(3)
    sim = np.sort(np.clip(rng.normal(0.15, 0.22, 126) + np.r_[np.linspace(0.45, 0.1, 20), np.zeros(106)], -0.6, 0.98))[::-1]
    col = np.array(["#BFBFBF"] * 13 + [BLUE] * 16 + ["#DDEBF7"] * 97, dtype=object)
    chosen = 29 + rng.choice(97, 16, replace=False)
    col[chosen] = "#5B9BD5"
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.bar(np.arange(126), sim, color=col, width=0.9, edgecolor=["#1F3864" if i in chosen else "none" for i in range(126)], linewidth=0.6)
    ax.axvline(12.5, color=GREY, ls=":", lw=1); ax.axvline(28.5, color=GREY, ls=":", lw=1)
    ax.text(6, 1.02, "13 bị bỏ", ha="center", fontsize=8.5, color="#404040")
    ax.text(20.5, 1.02, "16 khó (chọn)", ha="center", fontsize=8.5, color=BLUE)
    ax.text(77, 1.02, "97 còn lại → chọn ngẫu nhiên 16 (viền đậm)", ha="center", fontsize=8.5, color=NAVY)
    ax.set_xlim(-1, 126); ax.set_ylim(-0.7, 1.12)
    ax.set_xlabel("Thứ hạng ứng viên theo độ giống với anchor (0 = giống nhất)")
    ax.set_ylabel("Cosine $s_{i,k}$")
    save(fig, "fig_3_5_adaptive.png")


# ---------------------------------------------------------------- Hình 3.6
def fig_expected():
    n_other = 63
    exp_same_cand = P                                      # tỷ lệ ứng viên cùng lớp kỳ vọng
    exp_same_32 = 32 * P
    p_any = 1 - (1 - P) ** n_other
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    b = axes[0].bar(range(10), 100 * exp_same_cand, color=GROUP_COL)
    axes[0].bar_label(b, labels=[f"{100 * v:.1f}" for v in exp_same_cand], fontsize=7)
    axes[0].set_ylabel("% ứng viên âm cùng lớp")
    axes[0].set_title("Tỷ lệ kỳ vọng mẫu âm giả trong 126 ứng viên", fontsize=10)
    b = axes[1].bar(range(10), exp_same_32, color=GROUP_COL)
    axes[1].bar_label(b, labels=[f"{v:.1f}" for v in exp_same_32], fontsize=7)
    axes[1].set_ylabel("Số mẫu âm cùng lớp (trên 32)")
    axes[1].set_title("Chọn ngẫu nhiên 32: số mẫu âm giả kỳ vọng", fontsize=10)
    for ax in axes:
        ax.set_xticks(range(10), CLASSES_VI, rotation=35, ha="right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_3_6_expected.png")
    return exp_same_cand, exp_same_32, p_any


# ---------------------------------------------------------------- Hình 4.1
def fig_train_step():
    fig, ax = plt.subplots(figsize=(9.4, 3.0))
    ax.set_xlim(0, 13); ax.set_ylim(0, 3.6); ax.axis("off")
    items = [("Lô 64 ảnh\n(+ nhãn y)", "#F2F2F2"), ("2 phiên bản\n128 ảnh", "#EAF2FA"), ("SimCLRNet\nz: 128×128", LIGHT),
             ("S = Z·Zᵀ\nứng viên\n128×126", LIGHT), ("Chọn 32\nngẫu nhiên /\nthích nghi", BLUE), ("NT-Xent\nτ = 0,5", "#FFF2CC"),
             ("Lan truyền\nngược, Adam", "#EEF5E9")]
    x = 0.05
    for i, (t, c) in enumerate(items):
        box(ax, x, 1.4, 1.6, 1.3, t, fc=c, fs=7.5, tc="white" if c == BLUE else "black")
        if i < len(items) - 1:
            arrow(ax, x + 1.6, 2.05, x + 1.85, 2.05)
        x += 1.85
    ax.annotate("", xy=(8.4, 1.35), xytext=(0.85, 1.35), arrowprops=dict(arrowstyle="-|>", color=GREY, ls="--",
                connectionstyle="arc3,rad=0.25"))
    ax.text(4.6, 0.2, "nhãn y chỉ dùng để ghi tỷ lệ mẫu âm cùng lớp vào nhật ký, không vào hàm mất mát", ha="center", fontsize=8, color=GREY)
    save(fig, "fig_4_1_train_step.png")


# ---------------------------------------------------------------- Hình 5.1
def fig_pilot():
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    metrics = ["Macro-F1 trung bình", "Recall TB 3 lớp ít ảnh"]
    rnd, ada = [22.15, 2.33], [20.39, 1.11]
    x = np.arange(2)
    b1 = ax.bar(x - 0.18, rnd, 0.36, color=GREY, label="Ngẫu nhiên (32 mẫu)")
    b2 = ax.bar(x + 0.18, ada, 0.36, color=BLUE, label="Thích nghi (32 mẫu)")
    for b in (b1, b2):
        ax.bar_label(b, labels=[f"{v:.2f}".replace(".", ",") + "%" for v in b.datavalues], fontsize=8)
    ax.set_xticks(x, metrics)
    ax.set_ylabel("%")
    ax.set_ylim(0, 27)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_5_1_pilot.png")


if __name__ == "__main__":
    fig_distribution(); fig_contrastive_sphere(); fig_simclr(); fig_temperature(); fig_residual()
    fig_pipeline(); fig_split(); fig_resnet(); fig_sim_matrix(); fig_adaptive()
    e1, e2, pa = fig_expected()
    fig_train_step(); fig_pilot()
    print("Tỷ lệ kỳ vọng:", np.round(100 * e1, 2), np.round(e2, 2), np.round(100 * pa, 1))
    print("Trung bình theo anchor (sum p^2):", round(100 * float((P ** 2).sum()), 2))
