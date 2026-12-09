"""Bước 3 - Hai cách chọn mẫu âm cho SimCLR.

Quy ước: một lô B ảnh gốc tạo 2B phiên bản, xếp thành z = [z1; z2] (2B x d).
Phiên bản i có cặp dương là (i + B) mod 2B. Bỏ chính nó và cặp dương, còn 2B - 2 ứng viên âm
(B = 64 -> 126 ứng viên). Cả hai cấu hình đều chọn đúng K = 32 mẫu âm cho mỗi phiên bản.

* Chọn ngẫu nhiên : lấy 32 trong 126 ứng viên, ngẫu nhiên đều, không lặp.
* Chọn thích nghi : (sau giai đoạn khởi động 20% số vòng đầu)
    1. Tính S = Z @ Z.T trên lô hiện tại (không lan truyền gradient qua bước chọn).
    2. Xếp 126 ứng viên theo độ giống giảm dần.
    3. Bỏ ceil(10% * 126) = 13 ứng viên giống nhất (nghi là cùng lớp - "false negative").
    4. Trong 113 ứng viên còn lại, lấy 16 ứng viên giống nhất (mẫu âm khó).
    5. Lấy ngẫu nhiên thêm 16 trong 97 ứng viên chưa chọn.

Các hàm trả về VỊ TRÍ trong danh sách ứng viên của từng hàng (giá trị 0..2B-3);
dùng `candidate_index` để đổi sang chỉ số phiên bản thật (0..2B-1).
"""
import math

import torch


def positive_index(n: int, device=None) -> torch.Tensor:
    """Chỉ số cặp dương của từng phiên bản: (i + B) mod 2B, với n = 2B."""
    b = n // 2
    return (torch.arange(n, device=device) + b) % n


def candidate_index(n: int, device=None) -> torch.Tensor:
    """Ma trận (n, n-2): hàng i liệt kê chỉ số các ứng viên âm của phiên bản i (bỏ i và cặp dương)."""
    idx = torch.arange(n, device=device)
    pos = positive_index(n, device)
    mask = torch.ones(n, n, dtype=torch.bool, device=device)
    mask[idx, idx] = False
    mask[idx, pos] = False
    return idx.unsqueeze(0).expand(n, n)[mask].view(n, n - 2)


def num_dropped(num_candidates: int, drop_frac: float = 0.10) -> int:
    """Số ứng viên giống nhất bị bỏ: làm tròn lên drop_frac * số ứng viên (126 -> 13)."""
    return int(math.ceil(round(drop_frac * num_candidates, 6)))


def select_random(n: int, num_candidates: int, k: int = 32, generator: torch.Generator = None,
                  device=None) -> torch.Tensor:
    """Mỗi hàng: k vị trí khác nhau, chọn ngẫu nhiên đều trong num_candidates ứng viên."""
    if k > num_candidates:
        raise ValueError(f"Cần {k} mẫu âm nhưng chỉ có {num_candidates} ứng viên")
    scores = torch.rand(n, num_candidates, generator=generator, device=device)
    return scores.argsort(dim=1)[:, :k]


def select_adaptive(cand_sim: torch.Tensor, k: int = 32, drop_frac: float = 0.10, num_hard: int = 16,
                    generator: torch.Generator = None, return_parts: bool = False):
    """Chọn thích nghi theo độ giống.

    cand_sim : (n, num_candidates) độ tương đồng cosine giữa phiên bản i và các ứng viên của nó.
    Trả về (n, k) vị trí đã chọn = [num_hard mẫu khó | k - num_hard mẫu ngẫu nhiên].
    Nếu return_parts=True, trả thêm dict {'dropped', 'hard', 'random'} (vị trí từng nhóm).
    """
    n, m = cand_sim.shape
    n_drop = num_dropped(m, drop_frac)
    n_rand = k - num_hard
    if n_drop + k > m:
        raise ValueError(f"Không đủ ứng viên: bỏ {n_drop} + chọn {k} > {m}")
    with torch.no_grad():
        # Xếp hạng theo độ giống giảm dần; lấy (n_drop + num_hard) ứng viên đứng đầu bằng topk.
        top = torch.topk(cand_sim.detach(), n_drop + num_hard, dim=1).indices
        dropped = top[:, :n_drop]
        hard = top[:, n_drop:]
        # Các ứng viên còn lại (chưa bị bỏ, chưa được chọn) -> chọn ngẫu nhiên n_rand.
        taken = torch.zeros(n, m, dtype=torch.bool, device=cand_sim.device)
        taken.scatter_(1, top, True)
        scores = torch.rand(n, m, generator=generator, device=cand_sim.device)
        scores = scores.masked_fill(taken, float("inf"))       # đẩy các ứng viên đã dùng về cuối
        rand = scores.argsort(dim=1)[:, :n_rand]
        selected = torch.cat([hard, rand], dim=1)
    if return_parts:
        return selected, {"dropped": dropped, "hard": hard, "random": rand}
    return selected
