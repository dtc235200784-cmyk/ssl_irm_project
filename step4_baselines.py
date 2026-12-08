"""
BƯỚC 4: Hai phương pháp cơ sở - ERM và IRM (IRMv1), huấn luyện từ đầu.

Chạy:  python step4_baselines.py [--seed 0] [--force]
Kết quả: outputs/results/{erm,irm}_seed0.json, outputs/step4_curves.png
"""
import argparse
import os

from src.config import Config
from src.datasets import load_colored_mnist
from src.pipeline import run_experiment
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
    results = [run_experiment(splits, cfg, m, args.seed, device, force=args.force) for m in ("erm", "irm")]
    plot_curves(results, os.path.join(cfg.output_dir, "step4_curves.png"))


if __name__ == "__main__":
    main()
