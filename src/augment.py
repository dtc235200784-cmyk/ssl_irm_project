"""
Bước 2 - Tăng cường dữ liệu (data augmentation) cho học tương phản kiểu SimCLR.

Toàn bộ phép biến đổi được VECTOR HOÁ trên cả batch (chạy nhanh trên CPU/GPU):
  1. Random resized crop  : cắt ngẫu nhiên một vùng rồi phóng về kích thước gốc (dùng affine_grid + grid_sample).
  2. Color distortion     : (tương tự color jitter + random grayscale trong SimCLR gốc)
       - thay đổi độ sáng từng kênh,
       - hoán đổi kênh đỏ <-> xanh (tương tự đổi "hue"),
       - chuyển ảnh về "xám" (2 kênh bằng nhau) -> xoá thông tin màu.
Color distortion là thành phần chuẩn của SimCLR; với Colored MNIST nó khuyến khích biểu diễn
không phụ thuộc vào màu (đặc trưng giả).
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class AugConfig:
    crop_scale: tuple = (0.5, 1.0)   # tỉ lệ diện tích vùng cắt
    crop_ratio: tuple = (0.75, 1.33) # tỉ lệ khung hình vùng cắt
    color: bool = True               # bật/tắt color distortion (dùng cho ablation)
    p_color: float = 0.8             # xác suất áp dụng color jitter
    brightness: float = 0.4          # biên độ thay đổi độ sáng mỗi kênh
    p_swap: float = 0.5              # xác suất hoán đổi kênh màu
    p_gray: float = 0.2              # xác suất chuyển về ảnh xám


class SimCLRAugment:
    def __init__(self, cfg: AugConfig = AugConfig()):
        self.cfg = cfg

    def random_resized_crop(self, x: torch.Tensor) -> torch.Tensor:
        b, dev = x.size(0), x.device
        lo, hi = self.cfg.crop_scale
        area = torch.empty(b, device=dev).uniform_(lo, hi)
        log_r = torch.empty(b, device=dev).uniform_(*torch.log(torch.tensor(self.cfg.crop_ratio)).tolist())
        ratio = torch.exp(log_r)
        sx = torch.sqrt(area * ratio).clamp(max=1.0)       # nửa bề rộng (toạ độ chuẩn hoá [-1, 1])
        sy = torch.sqrt(area / ratio).clamp(max=1.0)
        tx = (torch.rand(b, device=dev) * 2 - 1) * (1 - sx)
        ty = (torch.rand(b, device=dev) * 2 - 1) * (1 - sy)
        theta = torch.zeros(b, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 0, 2] = sx, tx
        theta[:, 1, 1], theta[:, 1, 2] = sy, ty
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def color_distort(self, x: torch.Tensor) -> torch.Tensor:
        b, dev = x.size(0), x.device
        c = self.cfg
        apply = (torch.rand(b, device=dev) < c.p_color).view(b, 1, 1, 1)
        factor = 1 + (torch.rand(b, x.size(1), 1, 1, device=dev) * 2 - 1) * c.brightness
        x = torch.where(apply, x * factor, x)
        swap = ((torch.rand(b, device=dev) < c.p_swap).view(b, 1, 1, 1)) & apply
        x = torch.where(swap, x.flip(1), x)
        gray = (torch.rand(b, device=dev) < c.p_gray).view(b, 1, 1, 1)
        x = torch.where(gray, x.max(1, keepdim=True).values.expand_as(x), x)
        return x.clamp(0, 1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = self.random_resized_crop(x)
        if self.cfg.color:
            x = self.color_distort(x)
        return x
