"""
Bước 1 - Dữ liệu đa môi trường Colored MNIST (Arjovsky et al., 2019, "Invariant Risk Minimization").

Ý tưởng:
  * Nhãn nhị phân y = 1 nếu chữ số >= 5, ngược lại y = 0; sau đó lật 25% nhãn (nhiễu)
    -> đặc trưng BẤT BIẾN (hình dạng chữ số) chỉ dự đoán đúng y khoảng 75%.
  * Tô màu ảnh: màu = y, rồi lật màu với xác suất e (khác nhau theo từng môi trường)
    -> đặc trưng GIẢ (màu) dự đoán đúng y khoảng (1 - e).
  * Môi trường train: e = 0.1, 0.2  => màu đúng 90% / 80% (mạnh hơn hình dạng 75%).
    Môi trường test:  e = 0.9       => màu chỉ đúng 10% -> mô hình "học vẹt màu" sẽ sụp đổ.
"""
import hashlib
import json
import os
from dataclasses import asdict, dataclass

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

from .config import DataConfig


# ----------------------------------------------------------------------------
# 1. Cấu trúc lưu một môi trường
# ----------------------------------------------------------------------------
@dataclass
class Environment:
    name: str
    e: float              # xác suất màu bị lật so với nhãn
    x: torch.Tensor       # (N, 2, H, W) float32 trong [0, 1]; kênh 0 = đỏ, kênh 1 = xanh lá
    y: torch.Tensor       # (N,) float32 nhãn nhị phân (đã có nhiễu)
    color: torch.Tensor   # (N,) float32: 0 = đỏ, 1 = xanh lá
    digit: torch.Tensor   # (N,) int64 chữ số gốc 0..9 (chỉ dùng để phân tích, KHÔNG dùng để huấn luyện)

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, idx, name: str) -> "Environment":
        return Environment(name, self.e, self.x[idx], self.y[idx], self.color[idx], self.digit[idx])

    def to_dict(self) -> dict:
        return dict(vars(self))   # không deep-copy tensor như asdict()

    @staticmethod
    def from_dict(d: dict) -> "Environment":
        return Environment(**d)


# ----------------------------------------------------------------------------
# 2. Tạo một môi trường từ ảnh MNIST xám
# ----------------------------------------------------------------------------
def _bernoulli(p: float, n: int, g: torch.Generator) -> torch.Tensor:
    return (torch.rand(n, generator=g) < p).float()


def _xor(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).abs()


def make_environment(images: torch.Tensor, digits: torch.Tensor, e: float, label_noise: float,
                     g: torch.Generator, downsample: bool = True, name: str = "") -> Environment:
    x = images.float() / 255.0                         # (N, 28, 28)
    if downsample:
        x = x[:, ::2, ::2]                             # (N, 14, 14)
    n = len(x)

    y = (digits >= 5).float()                          # nhãn "sạch" theo hình dạng
    y = _xor(y, _bernoulli(label_noise, n, g))         # thêm nhiễu nhãn 25%
    color = _xor(y, _bernoulli(e, n, g))               # màu tương quan với y, bị lật với xác suất e

    x = torch.stack([x, x], dim=1)                     # (N, 2, H, W)
    x[torch.arange(n), (1 - color).long()] = 0.0       # color=0 -> giữ kênh đỏ; color=1 -> giữ kênh xanh
    return Environment(name, e, x.contiguous(), y, color, digits.clone().long())


# ----------------------------------------------------------------------------
# 3. Dựng toàn bộ các môi trường train / val / test (có cache)
# ----------------------------------------------------------------------------
def build_colored_mnist(cfg: DataConfig) -> dict:
    g = torch.Generator().manual_seed(cfg.seed)
    mnist_tr = datasets.MNIST(cfg.root, train=True, download=True)
    mnist_te = datasets.MNIST(cfg.root, train=False, download=True)

    perm = torch.randperm(len(mnist_tr.targets), generator=g)
    x_tr, d_tr = mnist_tr.data[perm], mnist_tr.targets[perm]

    splits = {"train": [], "val": [], "test": []}
    k = len(cfg.train_envs)
    for i, e in enumerate(cfg.train_envs):
        # chia đều 60k ảnh train cho k môi trường, không trùng lặp
        env = make_environment(x_tr[i::k], d_tr[i::k], e, cfg.label_noise, g, cfg.downsample, f"env_e{e}")
        n_val = int(len(env) * cfg.val_fraction)
        splits["val"].append(env.subset(slice(0, n_val), f"val_e{e}"))
        splits["train"].append(env.subset(slice(n_val, None), f"train_e{e}"))

    for e in cfg.test_envs:
        # môi trường kiểm thử OOD dựng từ tập test MNIST (ảnh chưa từng thấy khi train)
        splits["test"].append(make_environment(mnist_te.data, mnist_te.targets, e, cfg.label_noise,
                                               g, cfg.downsample, f"test_e{e}"))
    return splits


def _cache_path(cfg: DataConfig) -> str:
    key = hashlib.md5(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:8]
    return os.path.join(cfg.root, f"colored_mnist_{key}.pt")


def load_colored_mnist(cfg: DataConfig, verbose: bool = True) -> dict:
    """Đọc từ cache nếu có, nếu không thì dựng mới và lưu lại (đổi cấu hình -> tự tạo cache mới)."""
    path = _cache_path(cfg)
    if os.path.exists(path):
        raw = torch.load(path)
        if verbose:
            print(f"[data] Đọc cache: {path}")
        return {s: [Environment.from_dict(d) for d in envs] for s, envs in raw.items()}

    splits = build_colored_mnist(cfg)
    os.makedirs(cfg.root, exist_ok=True)
    torch.save({s: [env.to_dict() for env in envs] for s, envs in splits.items()}, path)
    if verbose:
        print(f"[data] Đã dựng và lưu cache: {path}")
    return splits


# ----------------------------------------------------------------------------
# 4. Bọc thành Dataset / DataLoader của PyTorch
# ----------------------------------------------------------------------------
class EnvDataset(Dataset):
    """Trả về (x, y, env_id). `transform` sẽ được dùng ở Bước 2 để sinh các view tăng cường cho SSL."""

    def __init__(self, env: Environment, env_id: int, transform=None):
        self.env, self.env_id, self.transform = env, env_id, transform

    def __len__(self) -> int:
        return len(self.env)

    def __getitem__(self, i):
        x = self.env.x[i]
        if self.transform is not None:
            x = self.transform(x)
        return x, self.env.y[i], self.env_id


def make_env_loaders(envs, batch_size: int, shuffle: bool = True, transform=None, num_workers: int = 0):
    """Mỗi môi trường một DataLoader riêng -> IRM cần tính loss/penalty TÁCH RIÊNG theo từng môi trường."""
    return [DataLoader(EnvDataset(env, i, transform), batch_size=batch_size, shuffle=shuffle,
                       num_workers=num_workers, drop_last=shuffle)
            for i, env in enumerate(envs)]


def to_rgb(x: torch.Tensor) -> torch.Tensor:
    """(N, 2, H, W) -> (N, 3, H, W) với kênh xanh dương = 0, để hiển thị bằng matplotlib."""
    return torch.cat([x, torch.zeros_like(x[:, :1])], dim=1)
