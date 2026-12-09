"""Bước 3 - Kiểm tra hai cách chọn 32 mẫu âm.

Với B = 64 (126 ứng viên/phiên bản), kiểm tra trên nhiều lô ngẫu nhiên:
  * Chọn ngẫu nhiên: mỗi phiên bản nhận đúng 32 chỉ số khác nhau, không chứa chính nó và cặp dương;
    mỗi ứng viên được chọn với xác suất xấp xỉ 32/126.
  * Chọn thích nghi: bỏ đúng 13 ứng viên giống nhất; 16 mẫu khó là các ứng viên hạng 14..29;
    16 mẫu ngẫu nhiên lấy trong 97 ứng viên còn lại; không mẫu nào thuộc nhóm 13 đã bỏ.

Chạy:  python step3_check_negatives.py
"""
import argparse

import torch
import torch.nn.functional as F

from src.losses import similarity_parts
from src.negatives import num_dropped, positive_index, select_adaptive, select_random


def check_common(sel, cand_idx, n, k):
    real = cand_idx.gather(1, sel)                                   # chỉ số phiên bản thật
    rows = torch.arange(n).unsqueeze(1)
    assert sel.shape == (n, k)
    assert all(len(set(r.tolist())) == k for r in sel), "Có chỉ số bị lặp"
    assert not (real == rows).any(), "Chọn nhầm chính phiên bản đang xét"
    assert not (real == positive_index(n).unsqueeze(1)).any(), "Chọn nhầm cặp dương"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-neg", type=int, default=32)
    p.add_argument("--num-hard", type=int, default=16)
    p.add_argument("--drop-frac", type=float, default=0.10)
    p.add_argument("--trials", type=int, default=200)
    args = p.parse_args()

    B, k = args.batch_size, args.num_neg
    n, m = 2 * B, 2 * B - 2
    n_drop = num_dropped(m, args.drop_frac)
    n_rand = k - args.num_hard
    print(f"Lô {B} ảnh -> {n} phiên bản, {m} ứng viên/phiên bản. Chọn {k} mẫu âm.")
    print(f"Thích nghi: bỏ {n_drop} giống nhất -> {m - n_drop} còn lại -> lấy {args.num_hard} giống nhất "
          f"-> lấy ngẫu nhiên {n_rand} trong {m - n_drop - args.num_hard}.")
    assert (n_drop, m - n_drop, m - n_drop - args.num_hard) == (13, 113, 97) or B != 64

    gen = torch.Generator().manual_seed(0)
    hits = torch.zeros(m)
    for t in range(args.trials):
        z1 = F.normalize(torch.randn(B, 128, generator=gen), dim=1)
        z2 = F.normalize(z1 + 0.3 * torch.randn(B, 128, generator=gen), dim=1)
        _, cand_sim, cand_idx = similarity_parts(z1, z2)

        # --- Chọn ngẫu nhiên ---
        sel_r = select_random(n, m, k, generator=gen)
        check_common(sel_r, cand_idx, n, k)
        hits += torch.zeros(n, m).scatter_(1, sel_r, 1.0).sum(0)

        # --- Chọn thích nghi ---
        sel_a, parts = select_adaptive(cand_sim, k, args.drop_frac, args.num_hard, generator=gen, return_parts=True)
        check_common(sel_a, cand_idx, n, k)
        order = cand_sim.argsort(dim=1, descending=True)
        rank = order.argsort(dim=1)                                   # hạng 0 = giống nhất
        r_drop = rank.gather(1, parts["dropped"])
        r_hard = rank.gather(1, parts["hard"])
        r_rand = rank.gather(1, parts["random"])
        assert parts["dropped"].shape[1] == n_drop and (r_drop < n_drop).all()
        assert parts["hard"].shape[1] == args.num_hard
        assert ((r_hard >= n_drop) & (r_hard < n_drop + args.num_hard)).all()
        assert parts["random"].shape[1] == n_rand and (r_rand >= n_drop + args.num_hard).all()
        dropped_set = torch.zeros(n, m, dtype=torch.bool).scatter_(1, parts["dropped"], True)
        assert not dropped_set.gather(1, sel_a).any(), "Chọn phải ứng viên đã bị bỏ"

    freq = hits / (args.trials * n)
    print(f"\nChọn ngẫu nhiên: tần suất mỗi ứng viên được chọn = {freq.mean():.4f} "
          f"(min {freq.min():.4f}, max {freq.max():.4f}); lý thuyết = {k}/{m} = {k / m:.4f}")
    assert abs(freq.mean() - k / m) < 1e-6 and (freq - k / m).abs().max() < 0.03
    print(f"Chọn thích nghi: mọi phiên bản có đúng {k} chỉ số khác nhau, "
          f"không chứa chính nó, cặp dương hay {n_drop} ứng viên đã bỏ.")
    print(f"\nBước 3: TẤT CẢ KIỂM TRA ĐỀU ĐẠT ({args.trials} lô thử).")


if __name__ == "__main__":
    main()
