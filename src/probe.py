"""
Bước 3 - Đánh giá chất lượng biểu diễn học được bằng "linear probe" (đóng băng encoder).

  * label probe : hồi quy logistic dự đoán nhãn y   -> biểu diễn có hữu ích không?
  * color probe : hồi quy logistic dự đoán MÀU       -> biểu diễn còn chứa bao nhiêu thông tin giả?
  * shape probe : dự đoán nhãn hình dạng sạch (chữ số >= 5) -> biểu diễn chứa bao nhiêu thông tin bất biến?
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@torch.no_grad()
def extract_features(encoder, x: torch.Tensor, batch_size: int = 8192) -> np.ndarray:
    encoder.eval()
    params = list(encoder.parameters())
    device = params[0].device if params else torch.device("cpu")
    return torch.cat([encoder(x[i:i + batch_size].to(device)).cpu()
                      for i in range(0, len(x), batch_size)]).numpy()


def linear_probes(encoder, splits: dict, max_train: int = 20000, seed: int = 0) -> dict:
    feats = {env.name: extract_features(encoder, env.x) for s in splits.values() for env in s}
    rng = np.random.default_rng(seed)
    train_names = [env.name for env in splits["train"]]
    targets = {
        "label": lambda env: env.y.numpy(),
        "color": lambda env: env.color.numpy(),
        "shape": lambda env: (env.digit >= 5).float().numpy(),
    }
    all_envs = {env.name: env for s in splits.values() for env in s}
    res = {}
    for tname, fn in targets.items():
        X = np.concatenate([feats[n] for n in train_names])
        y = np.concatenate([fn(all_envs[n]) for n in train_names])
        idx = rng.choice(len(X), size=min(max_train, len(X)), replace=False)
        scaler = StandardScaler().fit(X[idx])
        clf = LogisticRegression(max_iter=500, C=1.0).fit(scaler.transform(X[idx]), y[idx])
        res[tname] = {n: float(clf.score(scaler.transform(feats[n]), fn(all_envs[n]))) for n in all_envs}
    return res
