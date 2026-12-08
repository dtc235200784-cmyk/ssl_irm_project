"""
Bước 2 & 4 - Các hàm mất mát.

1) NT-Xent (SimCLR, Chen et al., 2020): với batch 2N view, cặp (z_i, z_j) cùng ảnh gốc là "dương",
   2N-2 view còn lại là "âm":
       ℓ(i,j) = -log  exp(sim(z_i,z_j)/τ) / Σ_{k≠i} exp(sim(z_i,z_k)/τ)

2) IRMv1 penalty (Arjovsky et al., 2019): bình phương gradient của rủi ro môi trường e theo
   một bộ phân loại "giả" w = 1.0 đặt sau biểu diễn:
       P_e = || ∇_{w | w=1.0}  R_e(w · f(x)) ||²
   P_e = 0  <=>  w = 1 đã tối ưu cho môi trường e. Phạt tổng Σ_e P_e buộc bộ phân loại tối ưu
   đồng thời cho mọi môi trường -> chỉ dựa vào đặc trưng bất biến.
"""
import torch
import torch.nn.functional as F


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    n = z1.size(0)
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)           # (2N, d)
    sim = z @ z.t() / temperature                                 # (2N, 2N) cosine similarity / τ
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), float("-inf"))
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, targets)


def irm_penalty(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    scale = torch.tensor(1.0, device=logits.device, requires_grad=True)
    loss = F.binary_cross_entropy_with_logits(logits * scale, y)
    grad = torch.autograd.grad(loss, [scale], create_graph=True)[0]
    return grad.pow(2)
