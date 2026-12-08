"""
BƯỚC 2: Xây dựng & kiểm tra các thành phần: augmentation, encoder, projection head, NT-Xent, IRM penalty.

Chạy:  python step2_test_components.py
Kết quả: outputs/step2_augmentations.png + các phép kiểm tra in ra màn hình.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.augment import AugConfig, SimCLRAugment
from src.config import Config
from src.datasets import load_colored_mnist, to_rgb
from src.losses import irm_penalty, nt_xent
from src.models import Classifier, ProjectionHead, build_encoder
from src.utils import ensure_dir, set_seed


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def main():
    cfg = Config()
    set_seed(cfg.seed)
    out = ensure_dir(cfg.output_dir)
    splits = load_colored_mnist(cfg.data)
    x = splits["train"][0].x[:8]

    # 1) Minh hoạ augmentation: ảnh gốc + 2 view (có / không color distortion)
    aug_full, aug_crop = SimCLRAugment(AugConfig(color=True)), SimCLRAugment(AugConfig(color=False))
    rows = [("ảnh gốc", x), ("view 1 (crop+màu)", aug_full(x)), ("view 2 (crop+màu)", aug_full(x)),
            ("chỉ crop", aug_crop(x))]
    fig, axes = plt.subplots(len(rows), 8, figsize=(9, 4.8))
    for r, (name, imgs) in enumerate(rows):
        imgs = to_rgb(imgs).permute(0, 2, 3, 1).numpy()
        for c in range(8):
            axes[r, c].imshow(imgs[c]); axes[r, c].axis("off")
        axes[r, 0].text(-0.15, 0.5, name, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=8)
    fig.suptitle("Tăng cường dữ liệu cho SimCLR: hai view của cùng ảnh là một cặp dương", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "step2_augmentations.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Đã lưu {os.path.join(out, 'step2_augmentations.png')}")

    # 2) Kiến trúc
    enc, proj = build_encoder(), ProjectionHead()
    clf = Classifier(build_encoder())
    print(f"\n[model] Encoder Φ        : {count_params(enc):,} tham số, đầu ra {enc.out_dim} chiều")
    print(f"[model] Projection head g: {count_params(proj):,} tham số, đầu ra 128 chiều")
    print(f"[model] Classifier w∘Φ   : {count_params(clf):,} tham số")

    # 3) Kiểm tra NT-Xent: hai view giống hệt -> loss nhỏ; hai view ngẫu nhiên -> loss ≈ log(2N-1)
    z = torch.randn(256, 128)
    print(f"\n[NT-Xent] view trùng nhau      : {nt_xent(z, z, 0.5).item():.3f}  (nhỏ hơn)")
    print(f"[NT-Xent] view ngẫu nhiên       : {nt_xent(z, torch.randn(256, 128), 0.5).item():.3f}  "
          f"(≈ log(2N-1) = {torch.log(torch.tensor(511.)).item():.3f})")

    # 4) Kiểm tra IRM penalty: nhãn sinh đúng theo xác suất dự đoán (đã hiệu chỉnh) -> scale=1 tối ưu -> penalty ≈ 0
    g = torch.Generator().manual_seed(0)
    p_pred = torch.where(torch.rand(100_000, generator=g) < 0.5, 0.75, 0.25)
    y = (torch.rand(100_000, generator=g) < p_pred).float()      # y ~ Bernoulli(p_pred)
    logits = torch.log(p_pred / (1 - p_pred))
    print(f"\n[IRM] penalty khi bộ phân loại đã tối ưu (scale = 1): {irm_penalty(logits, y).item():.2e}  (≈ 0)")
    print(f"[IRM] penalty khi logit bị phóng đại ×3 (quá tự tin) : {irm_penalty(3 * logits, y).item():.2e}  (lớn)")

    # 5) Một bước forward/backward hoàn chỉnh
    xb = splits["train"][0].x[:256]
    loss = nt_xent(proj(enc(aug_full(xb))), proj(enc(aug_full(xb))))
    loss.backward()
    print(f"\n[check] forward/backward SimCLR trên batch 256: loss = {loss.item():.3f}  ->  OK")


if __name__ == "__main__":
    main()
