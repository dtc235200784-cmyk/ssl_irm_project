"""
BƯỚC 5: Kết hợp học tương phản tự giám sát với IRM.

  ssl_erm    : encoder SimCLR + tinh chỉnh ERM               (SSL một mình có đủ không?)
  ssl_irm    : encoder SimCLR + tinh chỉnh IRM               (SSL làm khởi tạo cho IRM)
  ssl_irm_cl : encoder SimCLR + tinh chỉnh IRM + α·NT-Xent   (đề xuất: giữ cấu trúc tương phản khi tinh chỉnh)

Mục tiêu tinh chỉnh của phương pháp đề xuất:
    L(Φ, w) = (1/|E|) Σ_e [ R_e(w∘Φ) + λ · ||∇_{w|w=1} R_e(w∘Φ)||² ] + α · L_NT-Xent(g∘Φ)

Chạy:  python step5_ssl_irm.py [--seed 0] [--force]
Kết quả: outputs/results/ssl_*_seed0.json, outputs/step5_curves.png
"""
import argparse
import os

from src.config import Config
from src.datasets import load_colored_mnist
from src.pipeline import load_result, run_experiment
from src.plots import plot_curves
from src.utils import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    device = get_device()
    splits = load_colored_mnist(cfg.data)
    results = [run_experiment(splits, cfg, m, args.seed, device, force=args.force)
               for m in ("ssl_erm", "ssl_irm", "ssl_irm_cl")]
    irm = load_result(cfg, "irm", args.seed)                 # thêm IRM (Bước 4) để so sánh nếu đã chạy
    plot_curves(([irm] if irm else []) + results, os.path.join(cfg.output_dir, "step5_curves.png"))


if __name__ == "__main__":
    main()
