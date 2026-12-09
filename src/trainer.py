"""Bước 4 - Vòng lặp huấn luyện SimCLR với hai cách chọn mẫu âm, và các hàm thống kê mẫu âm.

Nhãn lớp KHÔNG tham gia hàm mất mát. Nhãn chỉ dùng để ghi nhật ký: trong các mẫu âm đã chọn,
bao nhiêu phần trăm thực ra cùng lớp với phiên bản đang xét (false negative).
"""
import time

import torch

from .data import GROUPS
from .losses import nt_xent_selected, similarity_parts
from .negatives import select_adaptive, select_random


class RateMeter:
    """Cộng dồn tử số/mẫu số để tính các tỷ lệ trung bình trên cả vòng."""

    def __init__(self):
        self.num, self.den = {}, {}

    def add(self, name: str, num: float, den: float) -> None:
        self.num[name] = self.num.get(name, 0.0) + float(num)
        self.den[name] = self.den.get(name, 0.0) + float(den)

    def rates(self) -> dict:
        return {k: self.num[k] / self.den[k] for k in self.num if self.den[k] > 0}


def negative_stats(meter: RateMeter, labels: torch.Tensor, cand_idx: torch.Tensor,
                   selected: torch.Tensor, parts: dict = None) -> None:
    """Ghi tỷ lệ mẫu âm cùng lớp với anchor (dùng nhãn thật, chỉ để phân tích)."""
    same = labels[cand_idx] == labels.unsqueeze(1)               # (n, số ứng viên)
    sel_same = same.gather(1, selected).float()                   # (n, K)
    meter.add("same_class_candidates", same.float().sum(), same.numel())
    meter.add("same_class_selected", sel_same.sum(), sel_same.numel())
    for g, cls in GROUPS.items():
        rows = torch.isin(labels, torch.tensor(cls, device=labels.device))
        if rows.any():
            meter.add(f"same_class_selected_{g}", sel_same[rows].sum(), sel_same[rows].numel())
    if parts is not None:
        for name, pos in parts.items():
            s = same.gather(1, pos).float()
            meter.add(f"same_class_{name}", s.sum(), s.numel())


def choose_negatives(mode: str, cand_sim: torch.Tensor, num_neg: int, drop_frac: float, num_hard: int,
                     generator: torch.Generator):
    n, m = cand_sim.shape
    if mode == "random":
        return select_random(n, m, num_neg, generator=generator, device=cand_sim.device), None
    if mode == "adaptive":
        return select_adaptive(cand_sim, num_neg, drop_frac, num_hard, generator=generator, return_parts=True)
    raise ValueError(mode)


def train_one_epoch(model, loader, optimizer, scaler, device, mode: str, args, neg_gen,
                    max_steps: int = 0) -> dict:
    """Một vòng huấn luyện. mode = 'random' hoặc 'adaptive' (đã xử lý khởi động ở bên ngoài)."""
    model.train()
    meter = RateMeter()
    loss_sum, steps = 0.0, 0
    t0 = time.time()
    use_amp = scaler is not None and scaler.is_enabled()
    for v1, v2, y, _ in loader:
        v1 = v1.to(device, non_blocking=True)
        v2 = v2.to(device, non_blocking=True)
        labels = torch.cat([y, y]).to(device)                     # nhãn của 2B phiên bản (chỉ để thống kê)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            _, z = model(torch.cat([v1, v2], dim=0))
        z1, z2 = z.float().chunk(2, dim=0)
        pos_sim, cand_sim, cand_idx = similarity_parts(z1, z2)
        selected, parts = choose_negatives(mode, cand_sim, args.num_neg, args.drop_frac, args.num_hard, neg_gen)
        loss = nt_xent_selected(pos_sim, cand_sim, selected, args.tau)

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            negative_stats(meter, labels, cand_idx, selected, parts)
        loss_sum += loss.item()
        steps += 1
        if max_steps and steps >= max_steps:
            break
    out = {"loss": loss_sum / max(steps, 1), "steps": steps, "time_s": time.time() - t0}
    out.update(meter.rates())
    return out


@torch.no_grad()
def extract_features(encoder, loader, device):
    """Trích đặc trưng 512 chiều (bộ mã hoá đã đóng băng, không tăng cường ảnh)."""
    encoder.eval()
    feats, labels = [], []
    for x, y in loader:
        feats.append(encoder(x.to(device, non_blocking=True)).float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)
