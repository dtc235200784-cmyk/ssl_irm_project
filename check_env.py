"""Kiểm tra môi trường cài đặt (Bước 1.2). Chạy: python check_env.py"""
import platform
import sys

print(f"Python      : {sys.version.split()[0]}  ({platform.system()} {platform.machine()})")
if sys.version_info < (3, 10):
    print("  !! Cần Python >= 3.10")

ok = True
for name in ("torch", "torchvision", "numpy", "matplotlib", "sklearn", "tqdm"):
    try:
        mod = __import__(name)
        print(f"{name:<12}: {getattr(mod, '__version__', '?')}")
    except ImportError:
        ok = False
        print(f"{name:<12}: CHƯA CÀI  -> pip install {'scikit-learn' if name == 'sklearn' else name}")

if ok:
    import torch
    if torch.cuda.is_available():
        device = "cuda"
        print(f"GPU         : {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
        print("GPU         : Apple Silicon (MPS)")
    else:
        device = "cpu"
        print("GPU         : không có -> chạy bằng CPU (vẫn đủ cho Colored MNIST)")

    a = torch.randn(256, 256, device=device)
    print(f"Phép tính thử trên {device}: OK, tổng = {(a @ a).sum().item():.2f}")

    from torchvision import datasets
    datasets.MNIST("data", train=False, download=True)
    print("Tải MNIST   : OK (lưu trong thư mục data/)")
    print("\n==> Môi trường đã sẵn sàng. Chuyển sang 1.3!")
