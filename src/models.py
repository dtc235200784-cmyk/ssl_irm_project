"""
Bước 2 - Kiến trúc mô hình.

  Encoder Φ (MLP 2 tầng ẩn, giống bài báo IRM gốc) : ảnh (2,14,14) -> biểu diễn h ∈ R^256
  Projection head g (chỉ dùng cho SSL)            : h -> z ∈ R^128, tính loss tương phản trên z
  Classifier w (tuyến tính)                         : h -> logit (bài toán nhị phân)

Mô hình cuối cùng: f(x) = w · Φ(x). IRM yêu cầu w tối ưu ĐỒNG THỜI cho mọi môi trường.
"""
import torch
import torch.nn as nn


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int = 2 * 14 * 14, hidden: int = 256, out_dim: int = 256):
        super().__init__()
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim), nn.ReLU(inplace=True),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int = 256, hidden: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, out_dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class Classifier(nn.Module):
    """f(x) = w · Φ(x); trả về logit dạng (B,)."""

    def __init__(self, encoder: MLPEncoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.out_dim, 1)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)).squeeze(-1)


def build_encoder(hidden: int = 256, out_dim: int = 256, in_dim: int = 2 * 14 * 14) -> MLPEncoder:
    return MLPEncoder(in_dim=in_dim, hidden=hidden, out_dim=out_dim)
