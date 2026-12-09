"""Bước 1 - Dữ liệu CIFAR-10 mất cân bằng (CIFAR-10-LT, tỷ lệ 10:1).

Quy trình chia dữ liệu (theo sườn dự án):
  * Từ 50.000 ảnh train gốc, lấy riêng 500 ảnh mỗi lớp làm tập xác thực (5.000 ảnh).
  * Từ 45.000 ảnh còn lại (4.500 ảnh/lớp), lấy 18.390 ảnh huấn luyện theo phân phối đuôi dài:
        n_c = 4500 * 10^(-c/9), làm tròn đến hàng chục -> 4500, 3480, ..., 450.
  * Tập kiểm thử chuẩn 10.000 ảnh dùng để chấm cuối.
  * Seed cố định 42. Danh sách chỉ số ảnh (theo thứ tự trong tập train gốc của torchvision)
    được lưu vào splits/cifar10_lt_r10_seed42.json.
"""
import json
import os

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CLASSES_VI = ["Máy bay", "Ô tô", "Chim", "Mèo", "Hươu", "Chó", "Ếch", "Ngựa", "Tàu thủy", "Xe tải"]
NUM_CLASSES = 10

# Nhóm theo dõi: 3 lớp nhiều ảnh, 4 lớp trung gian, 3 lớp ít ảnh (ngựa, tàu thủy, xe tải)
GROUPS = {"many": [0, 1, 2], "medium": [3, 4, 5, 6], "few": [7, 8, 9]}
GROUP_NAMES_VI = {"many": "Nhiều ảnh", "medium": "Trung gian", "few": "Ít ảnh"}
FEW_CLASSES = GROUPS["few"]

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

DEFAULT_SPLIT = "splits/cifar10_lt_r10_seed42.json"


def class_group(c: int) -> str:
    for g, cls in GROUPS.items():
        if c in cls:
            return g
    raise ValueError(c)


def long_tail_counts(n_max: int = 4500, ratio: float = 10.0, num_classes: int = NUM_CLASSES,
                     round_to: int = 10) -> list:
    """Số ảnh huấn luyện mỗi lớp: n_c = n_max * ratio^(-c/(C-1)), làm tròn đến `round_to`."""
    counts = []
    for c in range(num_classes):
        n = n_max * ratio ** (-c / (num_classes - 1))
        counts.append(int(round(n / round_to)) * round_to)
    return counts


# ---------------------------------------------------------------------------
# Nạp CIFAR-10 (hoặc dữ liệu giả cùng kích thước để kiểm tra mã khi không có mạng)
# ---------------------------------------------------------------------------
class FakeCIFAR10:
    """Dữ liệu GIẢ có cùng giao diện với torchvision.datasets.CIFAR10 (.data, .targets).

    Chỉ dùng để kiểm tra chương trình chạy đúng khi không tải được CIFAR-10.
    Mỗi lớp có một màu nền và một hoạ tiết sọc riêng cộng nhiễu, nên vẫn có tín hiệu để học.
    Kết quả trên dữ liệu giả KHÔNG có ý nghĩa khoa học.
    """

    def __init__(self, train: bool = True, per_class: int = None, seed: int = 0):
        per_class = per_class or (5000 if train else 1000)
        rng = np.random.RandomState(seed + (0 if train else 1))
        colors = np.random.RandomState(123).randint(40, 216, size=(NUM_CLASSES, 3))
        targets = np.repeat(np.arange(NUM_CLASSES), per_class)
        rng.shuffle(targets)
        n = len(targets)
        yy, xx = np.mgrid[0:32, 0:32]
        data = np.empty((n, 32, 32, 3), dtype=np.uint8)
        for c in range(NUM_CLASSES):
            idx = np.flatnonzero(targets == c)
            freq = 2 + c  # mỗi lớp một tần số sọc
            stripes = (np.sin(2 * np.pi * freq * (xx + (c % 3) * yy) / 32) * 40)[None, :, :, None]
            noise = rng.normal(0, 30, size=(len(idx), 32, 32, 3))
            img = colors[c][None, None, None, :] + stripes + noise
            data[idx] = np.clip(img, 0, 255).astype(np.uint8)
        self.data = data
        self.targets = targets.tolist()
        self.classes = CLASSES


def load_cifar10(root: str = "data", train: bool = True, fake: bool = False):
    """Trả về đối tượng có .data (N, 32, 32, 3) uint8 và .targets (list nhãn)."""
    if fake:
        return FakeCIFAR10(train=train)
    return torchvision.datasets.CIFAR10(root=root, train=train, download=True)


# ---------------------------------------------------------------------------
# Chia dữ liệu
# ---------------------------------------------------------------------------
def make_split(targets, seed: int = 42, val_per_class: int = 500, counts: list = None,
               imbalance_ratio: float = 10.0) -> dict:
    """Tạo danh sách chỉ số ảnh cho tập huấn luyện (đuôi dài) và tập xác thực (cân bằng).

    Với mỗi lớp: xáo trộn chỉ số bằng seed, lấy `val_per_class` ảnh đầu cho tập xác thực,
    rồi lấy `counts[c]` ảnh tiếp theo (trong phần còn lại) cho tập huấn luyện.
    Hai tập không giao nhau theo cách xây dựng.
    """
    targets = np.asarray(targets)
    if counts is None:
        n_max = int(np.bincount(targets).min()) - val_per_class
        counts = long_tail_counts(n_max=n_max, ratio=imbalance_ratio)
    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    for c in range(NUM_CLASSES):
        idx = np.flatnonzero(targets == c)
        rng.shuffle(idx)
        val = idx[:val_per_class]
        rest = idx[val_per_class:]
        if counts[c] > len(rest):
            raise ValueError(f"Lớp {c} chỉ còn {len(rest)} ảnh, không đủ {counts[c]} ảnh huấn luyện")
        train_idx.append(np.sort(rest[: counts[c]]))
        val_idx.append(np.sort(val))
    train_idx = np.concatenate(train_idx)
    val_idx = np.concatenate(val_idx)
    return {
        "dataset": "CIFAR-10 (torchvision, train=True)",
        "seed": seed,
        "imbalance_ratio": imbalance_ratio,
        "train_counts": [int(x) for x in counts],
        "val_per_class": val_per_class,
        "num_train": int(len(train_idx)),
        "num_val": int(len(val_idx)),
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
    }


def save_split(split: dict, path: str = DEFAULT_SPLIT) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(split, f)


def load_split(path: str = DEFAULT_SPLIT) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Chưa có {path}. Hãy chạy `python step1_split_data.py` trước.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def subsample_per_class(indices, targets, fraction: float = None, per_class: int = None,
                        seed: int = 0) -> np.ndarray:
    """Lấy tập con phân tầng theo lớp (giữ nguyên tỷ lệ giữa các lớp).

    fraction : giữ round(n_c * fraction) ảnh mỗi lớp (dùng cho bài chạy thử nhanh, vd. 0.1 -> 1.839 ảnh).
    per_class: giữ tối đa `per_class` ảnh mỗi lớp (vd. 100 -> 1.000 ảnh kiểm thử).
    """
    indices = np.asarray(indices)
    if fraction is None and per_class is None:
        return indices
    targets = np.asarray(targets)
    rng = np.random.RandomState(seed)
    keep = []
    for c in range(NUM_CLASSES):
        idx = indices[targets[indices] == c].copy()
        rng.shuffle(idx)
        n = len(idx)
        if fraction is not None:
            n = max(1, int(round(n * fraction)))
        if per_class is not None:
            n = min(n, per_class)
        keep.append(np.sort(idx[:n]))
    return np.concatenate(keep)


# ---------------------------------------------------------------------------
# Biến đổi ảnh (augmentation) theo SimCLR
# ---------------------------------------------------------------------------
def simclr_transform(size: int = 32):
    """Cắt ngẫu nhiên tỷ lệ 0,2-1,0; lật ngang p=0,5; color jitter (0,4; 0,4; 0,4; 0,1) p=0,8; ảnh xám p=0,2."""
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.ToTensor(),
        T.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


def eval_transform():
    return T.Compose([T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])


class CIFARSubset(Dataset):
    """Tập con của CIFAR-10 theo danh sách chỉ số.

    two_views=True : trả về (view1, view2, nhãn, chỉ số) cho huấn luyện SimCLR.
                     Nhãn KHÔNG dùng trong hàm mất mát; chỉ dùng để ghi nhật ký
                     tỷ lệ mẫu âm cùng lớp.
    two_views=False: trả về (ảnh, nhãn) cho đánh giá.
    """

    def __init__(self, base, indices, transform, two_views: bool = False):
        indices = np.asarray(indices)
        self.data = base.data[indices]
        self.targets = np.asarray(base.targets)[indices]
        self.indices = indices
        self.transform = transform
        self.two_views = two_views

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img = Image.fromarray(self.data[i])
        y = int(self.targets[i])
        if self.two_views:
            return self.transform(img), self.transform(img), y, int(self.indices[i])
        return self.transform(img), y


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Đưa ảnh đã chuẩn hoá về [0, 1] để vẽ."""
    mean = torch.tensor(CIFAR_MEAN, device=x.device).view(-1, 1, 1)
    std = torch.tensor(CIFAR_STD, device=x.device).view(-1, 1, 1)
    return (x * std + mean).clamp(0, 1)
