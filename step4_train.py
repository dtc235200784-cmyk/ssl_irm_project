"""Bước 4a - Huấn luyện tự giám sát SimCLR với một trong hai cách chọn mẫu âm.

  python step4_train.py --negatives random   --seed 0
  python step4_train.py --negatives adaptive --seed 0

Một "cặp" là hai lần chạy cùng --seed: cùng danh sách ảnh, cùng trọng số ban đầu, cùng thứ tự lô
và cùng phép biến đổi ảnh; chỉ khác cách chọn mẫu âm. (Bộ sinh ngẫu nhiên cho việc chọn mẫu âm
tách riêng nên không làm lệch các nguồn ngẫu nhiên khác.)

Thiết lập mặc định theo sườn dự án: lô 64 ảnh gốc (bỏ lô cuối thiếu ảnh), 32 mẫu âm, Adam lr 0,001,
CosineAnnealingLR, tau = 0,5, 100 vòng; chọn thích nghi sau 20% số vòng đầu.

Checkpoint (trọng số, trạng thái bộ tối ưu, scheduler, số vòng, trạng thái ngẫu nhiên) được lưu
mỗi 10 vòng vào <out>/ckpt_last.pt. Nếu bị ngắt, chạy lại đúng lệnh cũ để tiếp tục.

Đầu ra trong <out> (mặc định runs/<negatives>_seed<seed>):
  config.json     cấu hình + tổng kiểm tra trọng số ban đầu
  train_log.csv   nhật ký từng vòng (loss, lr, tỷ lệ mẫu âm cùng lớp, thời gian)
  ckpt_last.pt    checkpoint để chạy tiếp
  encoder.pt      trọng số bộ mã hoá sau huấn luyện (dùng cho step4_evaluate.py)
"""
import argparse
import os
import time

import torch
from torch.utils.data import DataLoader

from src.data import CIFARSubset, DEFAULT_SPLIT, load_cifar10, load_split, simclr_transform, subsample_per_class
from src.model import SimCLRNet, count_params, weights_checksum
from src.trainer import train_one_epoch
from src.utils import CSVLogger, ensure_dir, get_device, rng_state, save_json, set_rng_state, set_seed

LOG_FIELDS = ["epoch", "mode", "loss", "lr", "same_class_selected", "same_class_candidates",
              "same_class_selected_many", "same_class_selected_medium", "same_class_selected_few",
              "same_class_dropped", "same_class_hard", "same_class_random", "steps", "time_s"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--negatives", choices=["random", "adaptive"], required=True, help="cách chọn mẫu âm")
    p.add_argument("--seed", type=int, default=0, help="seed khởi tạo; hai cấu hình cùng seed tạo thành một cặp")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64, help="số ảnh gốc mỗi lô")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--num-neg", type=int, default=32, help="số mẫu âm mỗi phiên bản")
    p.add_argument("--warmup-frac", type=float, default=0.2, help="tỷ lệ số vòng đầu chọn ngẫu nhiên (cấu hình thích nghi)")
    p.add_argument("--drop-frac", type=float, default=0.10, help="tỷ lệ ứng viên giống nhất bị bỏ (làm tròn lên)")
    p.add_argument("--num-hard", type=int, default=16, help="số mẫu âm lấy theo độ giống")
    p.add_argument("--width", type=int, default=64, help="độ rộng ResNet-18 (64 = chuẩn, 512 chiều)")
    p.add_argument("--train-fraction", type=float, default=None, help="chỉ dùng một phần tập huấn luyện (chạy thử)")
    p.add_argument("--split", default=DEFAULT_SPLIT)
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default=None)
    p.add_argument("--ckpt-every", type=int, default=10)
    p.add_argument("--no-resume", action="store_true", help="bỏ qua checkpoint cũ, huấn luyện lại từ đầu")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--amp", action="store_true", help="mixed precision trên GPU (nhanh hơn)")
    p.add_argument("--device", default="auto")
    p.add_argument("--max-steps-per-epoch", type=int, default=0, help="giới hạn số lô mỗi vòng (chỉ để kiểm tra mã)")
    p.add_argument("--fake-data", action="store_true", help="dữ liệu giả để kiểm tra mã (không cần mạng)")
    args = p.parse_args(argv)
    if args.out is None:
        args.out = os.path.join("runs", f"{args.negatives}_seed{args.seed}")
    return args


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, args, generators):
    tmp = path + ".tmp"
    torch.save({
        "epoch": epoch,                                   # số vòng đã hoàn thành
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "args": vars(args),
        "rng": rng_state(generators),
    }, tmp)
    os.replace(tmp, path)                                 # ghi xong mới thay file cũ -> không hỏng khi bị ngắt


def main(argv=None):
    args = parse_args(argv)
    device = get_device(args.device)
    ensure_dir(args.out)
    set_seed(args.seed)

    # ---- Mô hình: khởi tạo NGAY sau set_seed -> cùng seed thì cùng trọng số ban đầu ----
    model = SimCLRNet(width=args.width).to(device)
    init_checksum = weights_checksum(model)

    # ---- Dữ liệu ----
    base = load_cifar10(args.data_root, train=True, fake=args.fake_data)
    split = load_split(args.split)
    train_idx = subsample_per_class(split["train_idx"], base.targets, fraction=args.train_fraction, seed=args.seed)
    train_ds = CIFARSubset(base, train_idx, simclr_transform(), two_views=True)
    loader_gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        generator=loader_gen, persistent_workers=False)
    neg_gen = torch.Generator(device=device).manual_seed(args.seed + 10_000)   # riêng cho việc chọn mẫu âm
    generators = {"loader": loader_gen, "neg": neg_gen}

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    warmup_epochs = int(round(args.warmup_frac * args.epochs)) if args.negatives == "adaptive" else args.epochs

    # ---- Chạy tiếp từ checkpoint nếu có ----
    ckpt_path = os.path.join(args.out, "ckpt_last.pt")
    logger = CSVLogger(os.path.join(args.out, "train_log.csv"), LOG_FIELDS)
    start_epoch = 0
    if os.path.exists(ckpt_path) and not args.no_resume:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)   # trạng thái ngẫu nhiên phải ở CPU
        for key in ("negatives", "seed", "epochs", "batch_size", "width", "train_fraction"):
            if ckpt["args"].get(key) != getattr(args, key):
                raise SystemExit(f"Checkpoint {ckpt_path} có {key}={ckpt['args'].get(key)} khác lệnh hiện tại "
                                 f"({getattr(args, key)}). Đổi --out hoặc thêm --no-resume.")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        set_rng_state(ckpt["rng"], generators)
        start_epoch = ckpt["epoch"]
        logger.truncate_after(start_epoch)
        print(f"Chạy tiếp từ checkpoint: đã xong {start_epoch}/{args.epochs} vòng.")
    elif args.no_resume and os.path.exists(logger.path):
        os.remove(logger.path)
        logger = CSVLogger(logger.path, LOG_FIELDS)

    config = {"args": vars(args), "device": str(device), "num_train": len(train_ds),
              "steps_per_epoch": len(loader), "warmup_epochs": warmup_epochs if args.negatives == "adaptive" else None,
              "encoder_params": count_params(model.encoder), "init_weights_checksum": init_checksum,
              "torch": torch.__version__}
    save_json(config, os.path.join(args.out, "config.json"))
    print(f"[{args.negatives} | seed {args.seed}] {len(train_ds):,} ảnh, {len(loader)} lô/vòng, thiết bị {device}. "
          f"Tổng kiểm tra trọng số ban đầu: {init_checksum:.6f}")
    if args.negatives == "adaptive":
        print(f"Khởi động: {warmup_epochs} vòng đầu chọn ngẫu nhiên, sau đó chọn thích nghi.")

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        mode = "random" if epoch < warmup_epochs else "adaptive"
        stats = train_one_epoch(model, loader, optimizer, scaler, device, mode, args, neg_gen,
                                max_steps=args.max_steps_per_epoch)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        row = {"epoch": epoch + 1, "mode": mode, "lr": lr, **stats}
        logger.log({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
        print(f"Vòng {epoch + 1:3d}/{args.epochs} [{mode:8s}] loss {stats['loss']:.4f} | "
              f"mẫu âm cùng lớp {100 * stats.get('same_class_selected', 0):5.2f}% | {stats['time_s']:.1f}s", flush=True)
        if (epoch + 1) % args.ckpt_every == 0 or epoch + 1 == args.epochs:
            save_checkpoint(ckpt_path, model, optimizer, scheduler, scaler, epoch + 1, args, generators)

    torch.save({"encoder": model.encoder.state_dict(), "width": args.width, "args": vars(args)},
               os.path.join(args.out, "encoder.pt"))
    print(f"Xong sau {(time.time() - t_start) / 60:.1f} phút. Đã lưu {os.path.join(args.out, 'encoder.pt')}")


if __name__ == "__main__":
    main()
