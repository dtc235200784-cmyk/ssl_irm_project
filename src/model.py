"""Bước 2 - Bộ mã hoá ResNet-18 cho ảnh 32x32 và đầu chiếu MLP của SimCLR.

ResNet-18 chuẩn (He và cộng sự, 2016) được chỉnh cho ảnh nhỏ như trong SimCLR cho CIFAR:
  * tích chập đầu 3x3, bước trượt 1, đệm 1 (thay cho 7x7, bước trượt 2),
  * bỏ max-pool đầu,
  * bỏ lớp fully-connected cuối -> đầu ra 512 chiều sau average pooling.
Với width=64 (mặc định), kiến trúc trùng với torchvision.models.resnet18 sau các chỉnh sửa trên
(step2_check_simclr.py kiểm tra số tham số bằng nhau). Tham số `width` < 64 cho bản thu nhỏ để chạy thử.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    """ResNet-18 cho ảnh 32x32. Đầu ra: vector đặc trưng 8*width chiều (512 khi width=64)."""

    def __init__(self, width: int = 64, in_channels: int = 3):
        super().__init__()
        w = width
        self.conv1 = nn.Conv2d(in_channels, w, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(w)
        self.layer1 = self._make_layer(w, w, stride=1)
        self.layer2 = self._make_layer(w, 2 * w, stride=2)
        self.layer3 = self._make_layer(2 * w, 4 * w, stride=2)
        self.layer4 = self._make_layer(4 * w, 8 * w, stride=2)
        self.out_dim = 8 * w
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _make_layer(in_planes, planes, stride):
        return nn.Sequential(BasicBlock(in_planes, planes, stride), BasicBlock(planes, planes, 1))

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))          # không có max-pool
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)


class ProjectionHead(nn.Module):
    """MLP 512 -> 512 -> 128, có ReLU giữa hai lớp."""

    def __init__(self, in_dim: int = 512, hidden_dim: int = 512, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(inplace=True),
                                 nn.Linear(hidden_dim, out_dim))

    def forward(self, h):
        return self.net(h)


class SimCLRNet(nn.Module):
    """Bộ mã hoá f(.) + đầu chiếu g(.). forward trả về (h, z) với z đã chuẩn hoá L2."""

    def __init__(self, width: int = 64, proj_dim: int = 128):
        super().__init__()
        self.encoder = ResNet18(width=width)
        d = self.encoder.out_dim
        self.head = ProjectionHead(d, d, proj_dim)

    def forward(self, x):
        h = self.encoder(x)
        z = F.normalize(self.head(h), dim=1)
        return h, z


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def weights_checksum(module: nn.Module) -> float:
    """Tổng trị tuyệt đối các trọng số: dùng để xác nhận hai cấu hình cùng trọng số ban đầu."""
    with torch.no_grad():
        return float(sum(p.detach().double().abs().sum() for p in module.parameters()))
