"""
BƯỚC 1: Chuẩn bị dữ liệu đa môi trường + phân tích tương quan giả (spurious correlation).

Chạy:  python step1_prepare_data.py
Kết quả (thư mục outputs/):
  - step1_samples.png        : ảnh mẫu của từng môi trường
  - step1_env_stats.json     : thống kê từng môi trường (đưa vào bảng của báo cáo)
  - step1_motivation.json    : thí nghiệm động cơ - mô hình tuyến tính ERM bị "lừa" bởi màu
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.config import Config
from src.datasets import load_colored_mnist, to_rgb
from src.utils import ensure_dir, save_json, set_seed


def env_statistics(splits: dict) -> list:
    """Đo mức độ dự đoán nhãn của đặc trưng màu (giả) và hình dạng (bất biến) trong từng môi trường."""
    rows = []
    for split, envs in splits.items():
        for env in envs:
            shape_label = (env.digit >= 5).float()
            rows.append({
                "split": split,
                "env": env.name,
                "e": env.e,
                "N": len(env),
                "P(y=1)": round(env.y.mean().item(), 4),
                "acc_color_only": round((env.color == env.y).float().mean().item(), 4),
                "acc_shape_only": round((shape_label == env.y).float().mean().item(), 4),
            })
    return rows


def print_table(rows: list) -> None:
    header = f"{'split':<6} {'env':<12} {'e':>5} {'N':>7} {'P(y=1)':>7} {'màu→y':>7} {'hình→y':>7}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['split']:<6} {r['env']:<12} {r['e']:>5} {r['N']:>7} {r['P(y=1)']:>7.3f} "
              f"{r['acc_color_only']:>7.3f} {r['acc_shape_only']:>7.3f}")


def plot_samples(splits: dict, path: str, n_per_env: int = 10) -> None:
    envs = [env for s in ("train", "test") for env in splits[s]]
    fig, axes = plt.subplots(len(envs), n_per_env, figsize=(n_per_env * 1.1, len(envs) * 1.35))
    for r, env in enumerate(envs):
        imgs = to_rgb(env.x[:n_per_env]).permute(0, 2, 3, 1).numpy()
        for c in range(n_per_env):
            ax = axes[r, c]
            ax.imshow(imgs[c])
            ax.set_title(f"y={int(env.y[c])}", fontsize=8)
            ax.axis("off")
        axes[r, 0].text(-0.6, 0.5, env.name, transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=9)
    fig.suptitle("Colored MNIST: đỏ ≈ y=0, xanh ≈ y=1 (train); tương quan đảo ngược ở test_e0.9", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def motivation_experiment(splits: dict) -> dict:
    """
    Thí nghiệm động cơ: hồi quy logistic (ERM tuyến tính) trên dữ liệu gộp các môi trường train.
      (a) ảnh màu đầy đủ  -> mô hình dựa vào màu: train cao, test_e0.9 rất thấp.
      (b) ảnh xám (xoá màu) -> chỉ còn hình dạng: train thấp hơn nhưng ỔN ĐỊNH giữa các môi trường.
    Đây là lý do cần IRM (học bất biến) + SSL (biểu diễn tốt hơn).
    """
    def features(env, gray: bool):
        x = env.x.sum(1, keepdim=True) if gray else env.x       # gray: gộp 2 kênh -> mất thông tin màu
        return x.flatten(1).numpy()

    results = {}
    for name, gray in (("color_images", False), ("grayscale_images", True)):
        X = np.concatenate([features(e, gray) for e in splits["train"]])
        y = np.concatenate([e.y.numpy() for e in splits["train"]])
        clf = LogisticRegression(max_iter=300, C=0.1).fit(X, y)
        results[name] = {e.name: round(float(clf.score(features(e, gray), e.y.numpy())), 4)
                         for s in ("train", "val", "test") for e in splits[s]}
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-motivation", action="store_true", help="bỏ qua thí nghiệm logistic regression")
    args = parser.parse_args()

    cfg = Config()
    set_seed(cfg.seed)
    out = ensure_dir(cfg.output_dir)

    # 1) Dựng / đọc dữ liệu
    splits = load_colored_mnist(cfg.data)
    print(f"[data] Kích thước 1 ảnh: {tuple(splits['train'][0].x.shape[1:])}\n")

    # 2) Thống kê tương quan
    rows = env_statistics(splits)
    print_table(rows)
    save_json(rows, os.path.join(out, "step1_env_stats.json"))

    # 3) Ảnh minh hoạ
    plot_samples(splits, os.path.join(out, "step1_samples.png"))
    print(f"\n[plot] Đã lưu {os.path.join(out, 'step1_samples.png')}")

    # 4) Thí nghiệm động cơ
    if not args.skip_motivation:
        t0 = time.time()
        res = motivation_experiment(splits)
        print(f"\n[motivation] Logistic regression (ERM tuyến tính) - accuracy ({time.time() - t0:.0f}s):")
        envs = list(res["color_images"].keys())
        print(f"{'env':<12} {'ảnh màu':>9} {'ảnh xám':>9}")
        for e in envs:
            print(f"{e:<12} {res['color_images'][e]:>9.3f} {res['grayscale_images'][e]:>9.3f}")
        save_json(res, os.path.join(out, "step1_motivation.json"))


if __name__ == "__main__":
    main()
