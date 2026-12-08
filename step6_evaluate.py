"""
BƯỚC 6: Đánh giá độ tin cậy của các mô hình (một seed).

  * Accuracy theo môi trường (ID: train/val; OOD: test_e0.5, test_e0.9), accuracy môi trường xấu nhất
  * Hiệu chỉnh xác suất: ECE, NLL, Brier; biểu đồ reliability diagram

Chạy:  python step6_evaluate.py [--seed 0]     (cần chạy Bước 4 và 5 trước)
Kết quả: outputs/step6_results.md, outputs/step6_accuracy.png, outputs/step6_reliability.png,
         outputs/step6_curves.png
"""
import argparse
import os

from src.config import Config
from src.pipeline import METHODS, load_result
from src.plots import plot_accuracy_bars, plot_curves, plot_reliability


def results_table(results: list) -> str:
    lines = ["| Phương pháp | Acc train | Acc val (ID) | Acc test_e0.5 | Acc test_e0.9 | Acc môi trường xấu nhất "
             "| ECE test_e0.9 ↓ | NLL test_e0.9 ↓ | Brier test_e0.9 ↓ |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        e = r["metrics"]["envs"]
        val = [v["acc"] for k, v in e.items() if k.startswith("val")]
        lines.append(f"| {r['label']} | {r['metrics']['summary']['train_acc']:.3f} | {sum(val) / len(val):.3f} | "
                     f"{e['test_e0.5']['acc']:.3f} | {e['test_e0.9']['acc']:.3f} | "
                     f"{r['metrics']['summary']['worst_env_acc']:.3f} | {e['test_e0.9']['ece']:.3f} | "
                     f"{e['test_e0.9']['nll']:.3f} | {e['test_e0.9']['brier']:.3f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = Config()

    results = [r for m in METHODS if (r := load_result(cfg, m, args.seed)) is not None]
    missing = [m for m in METHODS if load_result(cfg, m, args.seed) is None]
    if missing:
        print(f"[!] Thiếu kết quả của: {missing} -> hãy chạy step4_baselines.py / step5_ssl_irm.py trước.")
    if not results:
        return

    table = results_table(results)
    print(table)
    with open(os.path.join(cfg.output_dir, "step6_results.md"), "w", encoding="utf-8") as f:
        f.write(f"# Kết quả Bước 6 (seed = {args.seed})\n\n{table}\n")
    plot_accuracy_bars(results, os.path.join(cfg.output_dir, "step6_accuracy.png"))
    plot_reliability(results, os.path.join(cfg.output_dir, "step6_reliability.png"), env="test_e0.9")
    plot_curves(results, os.path.join(cfg.output_dir, "step6_curves.png"))


if __name__ == "__main__":
    main()
