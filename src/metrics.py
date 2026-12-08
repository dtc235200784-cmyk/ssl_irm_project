"""
Bước 6 - Các thước đo độ tin cậy cho bài toán phân loại nhị phân.

  * Accuracy theo từng môi trường, accuracy môi trường xấu nhất (worst-environment accuracy).
  * ECE (Expected Calibration Error, Guo et al., 2017):
        ECE = Σ_b (|B_b| / N) · | acc(B_b) - conf(B_b) |
    với conf = xác suất của lớp được dự đoán, chia 15 khoảng (bins).
  * NLL (negative log-likelihood) và Brier score.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def predict_proba(model, x: torch.Tensor, batch_size: int = 8192, device=None) -> torch.Tensor:
    model.eval()
    device = device or next(model.parameters()).device
    out = [torch.sigmoid(model(x[i:i + batch_size].to(device))).cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(out)


def reliability_bins(p: torch.Tensor, y: torch.Tensor, n_bins: int = 15) -> dict:
    conf = torch.where(p >= 0.5, p, 1 - p)                  # độ tự tin của lớp được dự đoán, ∈ [0.5, 1]
    correct = ((p >= 0.5).float() == y).float()
    edges = torch.linspace(0.5, 1.0, n_bins + 1)
    idx = torch.bucketize(conf, edges[1:-1], right=True)    # chỉ số bin 0..n_bins-1
    bins = {"edges": edges.tolist(), "acc": [], "conf": [], "count": []}
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        bins["count"].append(n)
        bins["acc"].append(float(correct[m].mean()) if n else None)
        bins["conf"].append(float(conf[m].mean()) if n else None)
    return bins


def expected_calibration_error(p: torch.Tensor, y: torch.Tensor, n_bins: int = 15) -> float:
    bins = reliability_bins(p, y, n_bins)
    n = len(y)
    return float(sum(c / n * abs(a - f) for a, f, c in zip(bins["acc"], bins["conf"], bins["count"]) if c))


def binary_metrics(p: torch.Tensor, y: torch.Tensor, n_bins: int = 15) -> dict:
    p = p.clamp(1e-6, 1 - 1e-6)
    return {
        "acc": float(((p >= 0.5).float() == y).float().mean()),
        "ece": expected_calibration_error(p, y, n_bins),
        "nll": float(F.binary_cross_entropy(p, y)),
        "brier": float(((p - y) ** 2).mean()),
    }


def evaluate_model(model, splits: dict, n_bins: int = 15, keep_bins_for=("test",)) -> dict:
    """Trả về {tên_môi_trường: {acc, ece, nll, brier, [bins]}} + các chỉ số tổng hợp."""
    res = {"envs": {}}
    for split, envs in splits.items():
        for env in envs:
            p = predict_proba(model, env.x)
            m = binary_metrics(p, env.y, n_bins)
            m["split"] = split
            if split in keep_bins_for:
                m["bins"] = reliability_bins(p, env.y, n_bins)
            res["envs"][env.name] = m
    tr = [m for m in res["envs"].values() if m["split"] == "train"]
    te = [m for m in res["envs"].values() if m["split"] == "test"]
    res["summary"] = {
        "train_acc": sum(m["acc"] for m in tr) / len(tr),
        "test_acc_mean": sum(m["acc"] for m in te) / len(te),
        "worst_env_acc": min(m["acc"] for m in tr + te),
        "test_ece_mean": sum(m["ece"] for m in te) / len(te),
    }
    return res
