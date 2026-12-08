"""
Gom các bước thành "công thức" chạy thí nghiệm, dùng chung cho step3 -> step7.

Các phương pháp so sánh:
  erm         : ERM, huấn luyện từ đầu
  irm         : IRMv1, huấn luyện từ đầu
  ssl_erm     : encoder tiền huấn luyện SimCLR  + tinh chỉnh ERM
  ssl_irm     : encoder tiền huấn luyện SimCLR  + tinh chỉnh IRM
  ssl_irm_cl  : encoder tiền huấn luyện SimCLR  + tinh chỉnh IRM + α·NT-Xent   (PHƯƠNG PHÁP ĐỀ XUẤT)
"""
import json
import os
import time
from dataclasses import replace

import torch

from .augment import AugConfig
from .config import Config
from .metrics import evaluate_model
from .models import ProjectionHead, build_encoder
from .trainer import SSLConfig, TrainConfig, config_dict, pretrain_simclr, train_supervised
from .utils import ensure_dir, save_json, set_seed

METHODS = {
    "erm":        {"label": "ERM",                       "ssl": False, "train": {"method": "erm"}},
    "irm":        {"label": "IRM",                       "ssl": False, "train": {"method": "irm"}},
    "ssl_erm":    {"label": "SSL + ERM",                 "ssl": True,  "train": {"method": "erm"}},
    "ssl_irm":    {"label": "SSL + IRM",                 "ssl": True,  "train": {"method": "irm"}},
    "ssl_irm_cl": {"label": "SSL + IRM + CL (đề xuất)",  "ssl": True,  "train": {"method": "irm",
                                                                                "contrastive_weight": 0.1}},
}


def ssl_checkpoint_path(cfg: Config, seed: int, color_aug: bool = True) -> str:
    tag = "color" if color_aug else "crop"
    return os.path.join(cfg.checkpoint_dir, f"simclr_{tag}_seed{seed}.pt")


def get_ssl_encoder(splits, cfg: Config, seed: int, device, ssl_cfg: SSLConfig = None, force: bool = False):
    """Đọc encoder SimCLR từ checkpoint; nếu chưa có thì tiền huấn luyện và lưu lại."""
    ssl_cfg = ssl_cfg or SSLConfig()
    path = ssl_checkpoint_path(cfg, seed, ssl_cfg.color_aug)
    encoder = build_encoder(ssl_cfg.hidden, ssl_cfg.rep_dim)
    projector = ProjectionHead(ssl_cfg.rep_dim, ssl_cfg.rep_dim, ssl_cfg.proj_dim)
    if os.path.exists(path) and not force:
        ck = torch.load(path, map_location="cpu")
        encoder.load_state_dict(ck["encoder"]); projector.load_state_dict(ck["projector"])
        print(f"[SSL] Đọc encoder đã tiền huấn luyện: {path}")
        return encoder.to(device), projector.to(device), ck.get("history", [])
    print(f"[SSL] Tiền huấn luyện SimCLR (color_aug={ssl_cfg.color_aug}, seed={seed}) ...")
    set_seed(seed)
    encoder, projector, history = pretrain_simclr(splits, ssl_cfg, device)
    ensure_dir(cfg.checkpoint_dir)
    torch.save({"encoder": encoder.state_dict(), "projector": projector.state_dict(), "history": history,
                "config": config_dict(ssl_cfg)}, path)
    return encoder, projector, history


def run_experiment(splits, cfg: Config, method: str, seed: int, device, run_name: str = None,
                   train_overrides: dict = None, ssl_overrides: dict = None, force: bool = False,
                   verbose: bool = True) -> dict:
    """Huấn luyện + đánh giá một phương pháp; lưu kết quả JSON (bỏ qua nếu đã có, trừ khi force=True)."""
    spec = METHODS[method]
    run_name = run_name or method
    out_path = os.path.join(cfg.results_dir, f"{run_name}_seed{seed}.json")
    if os.path.exists(out_path) and not force:
        with open(out_path, encoding="utf-8") as f:
            print(f"[run] Đã có kết quả, bỏ qua: {out_path}")
            return json.load(f)

    train_cfg = replace(TrainConfig(), **{**spec["train"], **(train_overrides or {})})
    ssl_cfg = replace(SSLConfig(), **(ssl_overrides or {})) if spec["ssl"] else None
    encoder = projector = None
    if spec["ssl"]:
        encoder, projector, _ = get_ssl_encoder(splits, cfg, seed, device, ssl_cfg)

    print(f"[run] {run_name} (seed={seed})")
    set_seed(seed)
    t0 = time.time()
    model, history = train_supervised(splits, train_cfg, device, encoder, projector,
                                      AugConfig(color=ssl_cfg.color_aug if ssl_cfg else True), verbose)
    result = {
        "run_name": run_name, "method": method, "label": spec["label"], "seed": seed,
        "train_time_sec": round(time.time() - t0, 1),
        "config": config_dict(train_cfg, ssl_cfg),
        "metrics": evaluate_model(model, splits),
        "history": history,
    }
    save_json(result, out_path)
    ensure_dir(cfg.checkpoint_dir)
    torch.save(model.state_dict(), os.path.join(cfg.checkpoint_dir, f"{run_name}_seed{seed}.pt"))
    s = result["metrics"]["summary"]
    print(f"[run] {run_name}: train_acc={s['train_acc']:.3f}  test_mean={s['test_acc_mean']:.3f}  "
          f"worst_env={s['worst_env_acc']:.3f}  test_ECE={s['test_ece_mean']:.3f}  ({result['train_time_sec']}s)")
    return result


def load_result(cfg: Config, run_name: str, seed: int):
    path = os.path.join(cfg.results_dir, f"{run_name}_seed{seed}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)
