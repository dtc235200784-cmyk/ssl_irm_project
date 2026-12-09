"""Kiểm tra môi trường: phiên bản thư viện, GPU, và chạy thử ResNet-18 một lô 128 ảnh.

Chạy:  python check_env.py
"""
import platform
import time

import matplotlib
import numpy
import sklearn
import torch
import torchvision

from src.model import SimCLRNet, count_params

print(f"Python       {platform.python_version()}")
print(f"PyTorch      {torch.__version__}")
print(f"torchvision  {torchvision.__version__}")
print(f"numpy {numpy.__version__} | scikit-learn {sklearn.__version__} | matplotlib {matplotlib.__version__}")
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"GPU          {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)")
else:
    device = torch.device("cpu")
    print("GPU          KHÔNG có -> sẽ chạy trên CPU (rất chậm với ResNet-18; nên dùng Colab/Kaggle)")

model = SimCLRNet().to(device)
opt = torch.optim.Adam(model.parameters(), 1e-3)
x = torch.randn(128, 3, 32, 32, device=device)          # 64 ảnh gốc x 2 phiên bản
for i in range(4):
    if i == 1:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
    _, z = model(x)
    loss = z.sum()
    opt.zero_grad()
    loss.backward()
    opt.step()
if device.type == "cuda":
    torch.cuda.synchronize()
dt = (time.time() - t) / 3
print(f"ResNet-18 + đầu chiếu: {count_params(model):,} tham số; {dt * 1000:.0f} ms/lô 128 phiên bản "
      f"-> ước tính {dt * 287 / 60:.1f} phút/vòng (287 lô), chưa tính thời gian đọc và biến đổi ảnh.")
print("Môi trường OK.")
