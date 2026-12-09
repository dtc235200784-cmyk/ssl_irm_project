"""Bước 4b - Đánh giá bộ mã hoá bằng bộ phân loại tuyến tính (linear evaluation).

  python step4_evaluate.py --run runs/random_seed0
  python step4_evaluate.py --run runs/adaptive_seed0

Quy trình (theo sườn dự án):
  1. Đóng băng ResNet-18, bỏ đầu chiếu MLP; trích đặc trưng 512 chiều (không tăng cường ảnh).
  2. Gắn lớp tuyến tính 512 -> 10; huấn luyện 30 vòng trên ảnh train có nhãn bằng Adam, lr 0,01.
  3. Sau mỗi vòng tính Macro-F1 trên tập xác thực; giữ phiên bản có Macro-F1 xác thực cao nhất.
  4. Sau khi chốt, chấm MỘT lần trên tập kiểm thử chuẩn 10.000 ảnh.
Số liệu ghi lại: Macro-F1, recall từng lớp, recall trung bình 3 lớp ít ảnh (ngựa, tàu thủy, xe tải),
ma trận nhầm lẫn. Thêm: dùng nhãn để đo tỷ lệ mẫu âm được chọn thuộc cùng lớp với anchor.

Đầu ra trong thư mục run: metrics.json, linear_log.csv, confusion_matrix.png
"""
import argparse
import copy
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import (CIFARSubset, CLASSES_VI, DEFAULT_SPLIT, eval_transform, load_cifar10, load_split,
                      simclr_transform, subsample_per_class)
from src.losses import similarity_parts
from src.metrics import classification_metrics
from src.model import ResNet18, SimCLRNet
from src.negatives import select_adaptive, select_random
from src.trainer import RateMeter, extract_features, negative_stats
from src.utils import CSVLogger, get_device, load_json, save_json, set_seed


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="thư mục kết quả của step4_train.py")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--val-per-class", type=int, default=None, help="chỉ dùng một phần tập xác thực (chạy thử)")
    p.add_argument("--test-per-class", type=int, default=None, help="chỉ dùng một phần tập kiểm thử (chạy thử)")
    p.add_argument("--split", default=None, help="mặc định: file chia dữ liệu đã dùng khi huấn luyện")
    p.add_argument("--data-root", default=None, help="mặc định: thư mục dữ liệu đã dùng khi huấn luyện")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--analysis-batches", type=int, default=100,
                   help="số lô dùng để đo tỷ lệ mẫu âm cùng lớp với mô hình cuối (0 = bỏ qua)")
    p.add_argument("--fake-data", action="store_true")
    return p.parse_args(argv)


def train_linear(train_f, train_y, val_f, val_y, epochs, lr, batch_size, seed, device, log_path):
    """Huấn luyện lớp tuyến tính, chọn vòng có Macro-F1 trên tập xác thực cao nhất."""
    set_seed(seed)
    clf = nn.Linear(train_f.size(1), 10).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(train_f, train_y), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    logger = CSVLogger(log_path, ["epoch", "train_loss", "val_accuracy", "val_macro_f1", "val_few_recall"])
    best = {"val_macro_f1": -1.0}
    for ep in range(1, epochs + 1):
        clf.train()
        tot, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = nn.functional.cross_entropy(clf(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        clf.eval()
        with torch.no_grad():
            pred = clf(val_f.to(device)).argmax(1).cpu().numpy()
        m = classification_metrics(val_y.numpy(), pred)
        logger.log({"epoch": ep, "train_loss": f"{tot / n:.5f}", "val_accuracy": f"{m['accuracy']:.5f}",
                    "val_macro_f1": f"{m['macro_f1']:.5f}", "val_few_recall": f"{m['few_recall_mean']:.5f}"})
        if m["macro_f1"] > best["val_macro_f1"]:
            best = {"epoch": ep, "val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"],
                    "val_few_recall": m["few_recall_mean"], "state": copy.deepcopy(clf.state_dict())}
    clf.load_state_dict(best.pop("state"))
    return clf, best


@torch.no_grad()
def analyze_negatives(model, loader, device, cfg, max_batches):
    """Với mô hình cuối, trên cùng các lô: so tỷ lệ mẫu âm cùng lớp của hai cách chọn."""
    model.eval()
    gen = torch.Generator(device=device).manual_seed(0)
    meters = {"random": RateMeter(), "adaptive": RateMeter()}
    for b, (v1, v2, y, _) in enumerate(loader):
        if b >= max_batches:
            break
        _, z = model(torch.cat([v1, v2]).to(device))
        z1, z2 = z.float().chunk(2)
        _, cand_sim, cand_idx = similarity_parts(z1, z2)
        labels = torch.cat([y, y]).to(device)
        n, m = cand_sim.shape
        sel = select_random(n, m, cfg["num_neg"], generator=gen, device=device)
        negative_stats(meters["random"], labels, cand_idx, sel)
        sel, parts = select_adaptive(cand_sim, cfg["num_neg"], cfg["drop_frac"], cfg["num_hard"], generator=gen,
                                     return_parts=True)
        negative_stats(meters["adaptive"], labels, cand_idx, sel, parts)
    return {k: v.rates() for k, v in meters.items()}


def plot_confusion(cm, title, path):
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{100 * norm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(10), CLASSES_VI, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(10), CLASSES_VI, fontsize=8)
    ax.set_xlabel("Lớp dự đoán")
    ax.set_ylabel("Lớp thật")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Tỷ lệ theo hàng (recall)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    device = get_device(args.device)
    run_cfg = load_json(os.path.join(args.run, "config.json"))["args"]
    enc_ckpt = torch.load(os.path.join(args.run, "encoder.pt"), map_location=device, weights_only=False)
    encoder = ResNet18(width=enc_ckpt["width"]).to(device)
    encoder.load_state_dict(enc_ckpt["encoder"])
    for p in encoder.parameters():
        p.requires_grad_(False)                                  # đóng băng bộ mã hoá

    fake = args.fake_data or run_cfg.get("fake_data", False)
    data_root = args.data_root or run_cfg.get("data_root", "data")
    base = load_cifar10(data_root, train=True, fake=fake)
    test = load_cifar10(data_root, train=False, fake=fake)
    split = load_split(args.split or run_cfg.get("split", DEFAULT_SPLIT))
    seed = run_cfg["seed"]
    train_idx = subsample_per_class(split["train_idx"], base.targets, fraction=run_cfg.get("train_fraction"), seed=seed)
    val_idx = subsample_per_class(split["val_idx"], base.targets, per_class=args.val_per_class, seed=seed)
    test_idx = subsample_per_class(np.arange(len(test.targets)), test.targets, per_class=args.test_per_class, seed=seed)

    def feats(ds_base, idx):
        ds = CIFARSubset(ds_base, idx, eval_transform())
        dl = DataLoader(ds, batch_size=512, shuffle=False, num_workers=args.num_workers)
        return extract_features(encoder, dl, device)

    train_f, train_y = feats(base, train_idx)
    val_f, val_y = feats(base, val_idx)
    test_f, test_y = feats(test, test_idx)
    print(f"Đặc trưng: train {tuple(train_f.shape)}, val {tuple(val_f.shape)}, test {tuple(test_f.shape)}")

    log_path = os.path.join(args.run, "linear_log.csv")
    if os.path.exists(log_path):
        os.remove(log_path)
    clf, best = train_linear(train_f, train_y, val_f, val_y, args.epochs, args.lr, args.batch_size, seed,
                             device, log_path)
    with torch.no_grad():
        pred = clf(test_f.to(device)).argmax(1).cpu().numpy()
    test_m = classification_metrics(test_y.numpy(), pred)

    result = {
        "run": args.run, "negatives": run_cfg["negatives"], "seed": seed,
        "linear": {"epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size, **best},
        "num_train": len(train_idx), "num_val": len(val_idx), "num_test": len(test_idx),
        "test": test_m,
    }

    ckpt_path = os.path.join(args.run, "ckpt_last.pt")
    if args.analysis_batches > 0 and os.path.exists(ckpt_path):
        model = SimCLRNet(width=enc_ckpt["width"]).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model"])
        ds = CIFARSubset(base, train_idx, simclr_transform(), two_views=True)
        dl = DataLoader(ds, batch_size=run_cfg["batch_size"], shuffle=True, drop_last=True,
                        num_workers=args.num_workers, generator=torch.Generator().manual_seed(0))
        result["negatives_analysis"] = analyze_negatives(model, dl, device, run_cfg, args.analysis_batches)

    save_json(result, os.path.join(args.run, "metrics.json"))
    title = f"{'Ngẫu nhiên' if run_cfg['negatives'] == 'random' else 'Thích nghi'} (seed {seed}) - Macro-F1 {100 * test_m['macro_f1']:.2f}%"
    plot_confusion(test_m["confusion_matrix"], title, os.path.join(args.run, "confusion_matrix.png"))

    print(f"Vòng tốt nhất theo Macro-F1 xác thực: {best['epoch']} (Macro-F1 val = {100 * best['val_macro_f1']:.2f}%)")
    print(f"KIỂM THỬ: Macro-F1 = {100 * test_m['macro_f1']:.2f}% | Accuracy = {100 * test_m['accuracy']:.2f}% | "
          f"Recall TB 3 lớp ít ảnh = {100 * test_m['few_recall_mean']:.2f}%")
    print("Recall từng lớp: " + ", ".join(f"{CLASSES_VI[c]} {100 * r:.1f}%" for c, r in enumerate(test_m["recall_per_class"])))
    if "negatives_analysis" in result:
        na = result["negatives_analysis"]
        print("Tỷ lệ mẫu âm cùng lớp (mô hình cuối): "
              f"126 ứng viên {100 * na['random']['same_class_candidates']:.2f}% | "
              f"ngẫu nhiên 32 {100 * na['random']['same_class_selected']:.2f}% | "
              f"thích nghi 32 {100 * na['adaptive']['same_class_selected']:.2f}% "
              f"(13 bị bỏ {100 * na['adaptive']['same_class_dropped']:.2f}%, "
              f"16 khó {100 * na['adaptive']['same_class_hard']:.2f}%, "
              f"16 ngẫu nhiên {100 * na['adaptive']['same_class_random']:.2f}%)")
    print(f"Đã lưu {os.path.join(args.run, 'metrics.json')} và confusion_matrix.png")


if __name__ == "__main__":
    main()
