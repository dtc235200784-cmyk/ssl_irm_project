"""Cấu hình chung cho toàn bộ dự án."""
from dataclasses import dataclass, field


@dataclass
class DataConfig:
    root: str = "data"                       # nơi lưu MNIST gốc + file cache
    train_envs: tuple = (0.1, 0.2)           # e: xác suất màu "ngược" nhãn ở từng môi trường huấn luyện
    test_envs: tuple = (0.5, 0.9)            # môi trường kiểm thử OOD: 0.5 = màu vô nghĩa, 0.9 = tương quan đảo ngược
    label_noise: float = 0.25                # 25% nhãn bị lật -> hình dạng chữ số chỉ đúng 75%
    val_fraction: float = 0.1                # tách 10% mỗi môi trường train làm tập validation (in-distribution)
    downsample: bool = True                  # 28x28 -> 14x14 như bài báo IRM gốc (chạy nhanh trên CPU)
    seed: int = 0


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    output_dir: str = "outputs"
    results_dir: str = "outputs/results"     # mỗi lần chạy lưu 1 file JSON kết quả
    checkpoint_dir: str = "checkpoints"      # trọng số mô hình (không đẩy lên GitHub)
    seed: int = 0
