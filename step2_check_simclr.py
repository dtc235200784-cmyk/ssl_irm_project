"""Bước 2 - Kiểm tra các thành phần SimCLR trên một lô ảnh thử.

Kiểm tra:
  1. Mỗi ảnh tạo đủ hai phiên bản biến đổi độc lập (lưu hình minh hoạ).
  2. ResNet-18 cho ảnh 32x32 có đầu ra 512 chiều; số tham số khớp với torchvision.resnet18 đã chỉnh.
  3. Đầu chiếu 512 -> 512 -> 128, vector z đã chuẩn hoá L2.
  4. Cặp dương đúng: phiên bản i ghép với (i + B) mod 2B; mỗi phiên bản có 2B - 2 = 126 ứng viên âm.
  5. NT-Xent với 32 mẫu âm cho giá trị hữu hạn và khớp với công thức tính tay.

Chạy:  python step2_check_simclr.py   (thêm --fake-data nếu không có mạng)
"""
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader

from src.data import CIFARSubset, CLASSES_VI, DEFAULT_SPLIT, denormalize, load_cifar10, load_split, simclr_transform
from src.losses import nt_xent_full, nt_xent_selected, similarity_parts
from src.model import SimCLRNet, count_params
from src.negatives import candidate_index, positive_index, select_random
from src.utils import ensure_dir, set_seed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data")
    p.add_argument("--split", default=DEFAULT_SPLIT)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--fake-data", action="store_true")
    args = p.parse_args()
    set_seed(0)
    ensure_dir("outputs")

    base = load_cifar10(args.data_root, train=True, fake=args.fake_data)
    split = load_split(args.split)
    ds = CIFARSubset(base, split["train_idx"], simclr_transform(), two_views=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    v1, v2, y, idx = next(iter(loader))
    B = v1.size(0)
    print(f"[1] Một lô {B} ảnh gốc -> {2 * B} phiên bản. Kích thước mỗi phiên bản: {tuple(v1.shape[1:])}")
    assert v1.shape == v2.shape == (B, 3, 32, 32)
    assert not torch.allclose(v1, v2), "Hai phiên bản giống hệt nhau: biến đổi chưa ngẫu nhiên?"

    # Hình minh hoạ: mỗi lớp một ảnh gốc + 2 phiên bản biến đổi
    k = 10
    picks = [int(np.flatnonzero(ds.targets == c)[0]) for c in range(k)]
    orig = torch.stack([torchvision.transforms.functional.to_tensor(ds.data[i]) for i in picks])
    ds_first = [ds[i] for i in picks]
    va = torch.stack([denormalize(a) for a, _, _, _ in ds_first])
    vb = torch.stack([denormalize(b) for _, b, _, _ in ds_first])
    fig, axes = plt.subplots(3, k, figsize=(1.4 * k, 4.6))
    for j in range(k):
        for r, (imgs, name) in enumerate([(orig, "Ảnh gốc"), (va, "Phiên bản 1"), (vb, "Phiên bản 2")]):
            ax = axes[r, j]
            ax.imshow(imgs[j].permute(1, 2, 0).numpy())
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(name, fontsize=9)
        axes[0, j].set_title(CLASSES_VI[int(ds.targets[picks[j]])], fontsize=9)
    fig.tight_layout()
    fig.savefig("outputs/step2_views.png", dpi=150)
    print("    Đã lưu hình minh hoạ: outputs/step2_views.png")

    # Mô hình
    model = SimCLRNet(width=64)
    tv = torchvision.models.resnet18()
    tv.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    tv.maxpool = nn.Identity()
    tv.fc = nn.Identity()
    n_ours, n_tv = count_params(model.encoder), count_params(tv)
    print(f"[2] Tham số bộ mã hoá: {n_ours:,} (torchvision.resnet18 đã chỉnh: {n_tv:,})")
    assert n_ours == n_tv
    with torch.no_grad():
        h, z = model(torch.cat([v1, v2]))
    print(f"    h: {tuple(h.shape)}  z: {tuple(z.shape)}  |z| = {z.norm(dim=1).mean():.4f}")
    assert h.shape == (2 * B, 512) and z.shape == (2 * B, 128)
    assert torch.allclose(z.norm(dim=1), torch.ones(2 * B), atol=1e-5)
    print(f"[3] Đầu chiếu: {model.head.net}")

    # Cặp dương và ứng viên âm
    n = 2 * B
    pos = positive_index(n)
    cand = candidate_index(n)
    assert torch.equal(pos[pos], torch.arange(n))
    assert torch.all(idx.repeat(2)[pos] == idx.repeat(2)), "Cặp dương phải đến từ cùng ảnh gốc"
    assert cand.shape == (n, n - 2)
    for i in range(n):
        row = set(cand[i].tolist())
        assert i not in row and int(pos[i]) not in row and len(row) == n - 2
    print(f"[4] Cặp dương: phiên bản 0 <-> {int(pos[0])}, phiên bản {B} <-> {int(pos[B])}. "
          f"Mỗi phiên bản có {n - 2} ứng viên âm.")

    # Hàm mất mát
    z1, z2 = z[:B], z[B:]
    pos_sim, cand_sim, cand_idx = similarity_parts(z1, z2)
    sel = select_random(n, n - 2, 32, generator=torch.Generator().manual_seed(0))
    loss = nt_xent_selected(pos_sim, cand_sim, sel, args.tau)
    i = 5
    s = z @ z.t()
    negs = cand_idx[i, sel[i]]
    manual_i = -math.log(math.exp(s[i, pos[i]] / args.tau) /
                         (math.exp(s[i, pos[i]] / args.tau) + torch.exp(s[i, negs] / args.tau).sum().item()))
    per_row = torch.nn.functional.cross_entropy(
        torch.cat([pos_sim[:, None], cand_sim.gather(1, sel)], 1) / args.tau,
        torch.zeros(n, dtype=torch.long), reduction="none")
    assert abs(per_row[i].item() - manual_i) < 1e-4
    print(f"[5] NT-Xent (32 mẫu âm) = {loss.item():.4f}; NT-Xent đủ 126 mẫu âm = {nt_xent_full(z1, z2, args.tau).item():.4f}")
    print(f"    Hàng {i}: tính tay = {manual_i:.4f}, chương trình = {per_row[i].item():.4f} -> khớp")
    print(f"    Giá trị tham chiếu khi mô hình chưa học: log(33) = {math.log(33):.4f}")
    print("\nBước 2: TẤT CẢ KIỂM TRA ĐỀU ĐẠT.")


if __name__ == "__main__":
    main()
