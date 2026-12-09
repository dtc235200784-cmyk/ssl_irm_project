"""Bước 2 - Hàm mất mát NT-Xent (SimCLR) trên tập mẫu âm đã chọn.

    L(i, j) = -log [ exp(s(i,j)/tau) / ( exp(s(i,j)/tau) + sum_{k in N_i} exp(s(i,k)/tau) ) ]

trong đó j là cặp dương của i, N_i là 32 mẫu âm đã chọn cho i, s là cosine (tích vô hướng
của hai vector đã chuẩn hoá L2), tau = 0,5. Mất mát lấy trung bình trên cả 2B phiên bản.
"""
import torch
import torch.nn.functional as F

from .negatives import candidate_index, positive_index


def similarity_parts(z1: torch.Tensor, z2: torch.Tensor):
    """Tính S = Z @ Z.T và tách: độ giống cặp dương (n,), độ giống với các ứng viên (n, n-2)."""
    z = torch.cat([z1, z2], dim=0).float()
    n = z.size(0)
    sim = z @ z.t()
    pos_idx = positive_index(n, z.device)
    cand_idx = candidate_index(n, z.device)
    pos_sim = sim[torch.arange(n, device=z.device), pos_idx]
    cand_sim = sim.gather(1, cand_idx)
    return pos_sim, cand_sim, cand_idx


def nt_xent_selected(pos_sim: torch.Tensor, cand_sim: torch.Tensor, selected: torch.Tensor,
                     tau: float = 0.5) -> torch.Tensor:
    """NT-Xent chỉ với các mẫu âm ở vị trí `selected` (n, K) trong danh sách ứng viên."""
    neg_sim = cand_sim.gather(1, selected)                       # (n, K)
    logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1) / tau
    target = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, target)                       # cột 0 là cặp dương


def nt_xent_full(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
    """NT-Xent gốc của SimCLR dùng tất cả 2B-2 ứng viên (chỉ để đối chiếu/kiểm tra)."""
    pos_sim, cand_sim, _ = similarity_parts(z1, z2)
    all_idx = torch.arange(cand_sim.size(1), device=cand_sim.device).expand_as(cand_sim)
    return nt_xent_selected(pos_sim, cand_sim, all_idx, tau)
