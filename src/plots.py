"""Các hàm vẽ hình dùng cho báo cáo."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"erm": "#d62728", "irm": "#1f77b4", "ssl_erm": "#ff7f0e", "ssl_irm": "#2ca02c", "ssl_irm_cl": "#9467bd"}


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Đã lưu {path}")


def plot_ssl_loss(histories: dict, path: str):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for name, h in histories.items():
        ax.plot([r["epoch"] for r in h], [r["loss"] for r in h], label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel("NT-Xent loss"); ax.set_title("Tiền huấn luyện tương phản (SimCLR)")
    ax.grid(alpha=0.3); ax.legend()
    _save(fig, path)


def plot_curves(results: list, path: str, test_env: str = "test_e0.9", anneal_step: int = 190):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for r in results:
        steps = [h["step"] for h in r["history"]]
        c = COLORS.get(r["method"])
        axes[0].plot(steps, [h["train_acc"] for h in r["history"]], label=r["label"], color=c)
        axes[1].plot(steps, [h[f"{test_env}_acc"] for h in r["history"]], label=r["label"], color=c)
    for ax, t in zip(axes, ("Accuracy trên môi trường train", f"Accuracy trên {test_env} (OOD)")):
        ax.set_title(t); ax.set_xlabel("bước huấn luyện"); ax.grid(alpha=0.3)
        ax.axhline(0.75, ls="--", c="gray", lw=0.8)
        ax.axhline(0.5, ls=":", c="gray", lw=0.8)
        ax.axvline(anneal_step, ls="-.", c="gray", lw=0.8)
        ax.text(anneal_step + 6, 0.3, "IRM: λ tăng mạnh", fontsize=8, color="gray")
    axes[0].set_ylabel("accuracy")
    axes[1].legend(fontsize=8, loc="center right")
    _save(fig, path)


def plot_accuracy_bars(results: list, path: str):
    envs = [e for e in results[0]["metrics"]["envs"] if not e.startswith("val")]
    x = np.arange(len(envs))
    w = 0.8 / len(results)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, r in enumerate(results):
        acc = [r["metrics"]["envs"][e]["acc"] for e in envs]
        ax.bar(x + i * w - 0.4 + w / 2, acc, w, label=r["label"], color=COLORS.get(r["method"]))
    ax.axhline(0.75, ls="--", c="gray", lw=0.8, label="trần bất biến (75%)")
    ax.axhline(0.5, ls=":", c="gray", lw=0.8, label="đoán ngẫu nhiên")
    ax.set_xticks(x); ax.set_xticklabels(envs); ax.set_ylabel("accuracy"); ax.set_ylim(0, 1)
    ax.legend(fontsize=8, ncol=3, loc="upper right"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Accuracy theo từng môi trường")
    _save(fig, path)


def plot_reliability(results: list, path: str, env: str = "test_e0.9"):
    fig, axes = plt.subplots(1, len(results), figsize=(3.1 * len(results), 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, results):
        m = r["metrics"]["envs"][env]
        b = m["bins"]
        centers = [(lo + hi) / 2 for lo, hi in zip(b["edges"][:-1], b["edges"][1:])]
        width = b["edges"][1] - b["edges"][0]
        acc = [a if a is not None else 0 for a in b["acc"]]
        ax.bar(centers, acc, width=width, edgecolor="k", color=COLORS.get(r["method"], "C0"), alpha=0.8,
               label="accuracy thực tế")
        ax.plot([0.5, 1], [0.5, 1], "k--", lw=1, label="hiệu chỉnh hoàn hảo")
        ax.set_xlim(0.5, 1); ax.set_ylim(0, 1)
        ax.set_title(f"{r['label']}\nECE = {m['ece']:.3f}", fontsize=9)
        ax.set_xlabel("độ tự tin (confidence)")
    axes[0].set_ylabel("accuracy"); axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Biểu đồ độ tin cậy (reliability diagram) trên {env}", fontsize=10)
    _save(fig, path)
