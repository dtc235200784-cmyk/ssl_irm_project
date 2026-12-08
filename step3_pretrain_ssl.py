"""
BƯỚC 3: Tiền huấn luyện tương phản tự giám sát (SimCLR) + đánh giá biểu diễn bằng linear probe.

Chạy:  python step3_pretrain_ssl.py                 # có color distortion (mặc định)
       python step3_pretrain_ssl.py --no-color-aug  # ablation: chỉ random crop
Kết quả: checkpoints/simclr_*.pt, outputs/step3_ssl_loss.png, outputs/step3_probes.json
"""
import argparse
import os

import torch.nn as nn

from src.config import Config
from src.datasets import load_colored_mnist
from src.pipeline import get_ssl_encoder
from src.plots import plot_ssl_loss
from src.probe import linear_probes
from src.trainer import SSLConfig
from src.utils import get_device, save_json, set_seed


def print_probe_table(all_probes: dict):
    envs = list(next(iter(all_probes.values()))["label"].keys())
    for target, desc in (("label", "dự đoán nhãn y"), ("color", "dự đoán MÀU (thông tin giả)"),
                         ("shape", "dự đoán HÌNH DẠNG chữ số>=5 (thông tin bất biến)")):
        print(f"\nLinear probe - {desc}")
        print(f"{'biểu diễn':<22}" + "".join(f"{e:>12}" for e in envs))
        for name, pr in all_probes.items():
            print(f"{name:<22}" + "".join(f"{pr[target][e]:>12.3f}" for e in envs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=SSLConfig.epochs)
    ap.add_argument("--no-color-aug", action="store_true")
    ap.add_argument("--force", action="store_true", help="tiền huấn luyện lại dù đã có checkpoint")
    args = ap.parse_args()

    cfg = Config()
    set_seed(args.seed)
    device = get_device()
    print(f"[device] {device}")
    splits = load_colored_mnist(cfg.data)

    ssl_cfgs = {"SimCLR (crop+màu)": SSLConfig(epochs=args.epochs, color_aug=True)}
    if args.no_color_aug:
        ssl_cfgs = {"SimCLR (chỉ crop)": SSLConfig(epochs=args.epochs, color_aug=False)}

    probes, histories = {"Pixel thô (không học)": linear_probes(nn.Flatten(), splits)}, {}
    for name, ssl_cfg in ssl_cfgs.items():
        encoder, _, history = get_ssl_encoder(splits, cfg, args.seed, device, ssl_cfg, force=args.force)
        histories[name] = history
        probes[name] = linear_probes(encoder.cpu(), splits)

    print_probe_table(probes)
    tag = "crop" if args.no_color_aug else "color"
    save_json(probes, os.path.join(cfg.output_dir, f"step3_probes_{tag}.json"))
    if all(histories.values()):
        plot_ssl_loss(histories, os.path.join(cfg.output_dir, f"step3_ssl_loss_{tag}.png"))


if __name__ == "__main__":
    main()
