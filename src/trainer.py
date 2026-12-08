"""
Bước 3 + 4 + 5 - Các vòng lặp huấn luyện.

  pretrain_simclr()   : học tương phản tự giám sát (KHÔNG dùng nhãn y, KHÔNG dùng nhãn môi trường).
  train_supervised()  : huấn luyện bộ phân loại với một trong các mục tiêu
        ERM            : L = (1/|E|) Σ_e R_e
        IRM            : L = (1/|E|) Σ_e [ R_e + λ · P_e ]
        SSL + IRM      : như IRM nhưng encoder được khởi tạo từ SimCLR
        SSL + IRM + CL : L = (1/|E|) Σ_e [ R_e + λ · P_e ] + α · L_NT-Xent   (mục tiêu kết hợp đề xuất)
"""
import copy
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from .augment import AugConfig, SimCLRAugment
from .losses import irm_penalty, nt_xent
from .metrics import predict_proba
from .models import Classifier, ProjectionHead, build_encoder


# =============================================================================
# 1. Tiền huấn luyện tương phản (SimCLR)
# =============================================================================
@dataclass
class SSLConfig:
    epochs: int = 30
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-5
    temperature: float = 0.5
    hidden: int = 256
    rep_dim: int = 256
    proj_dim: int = 128
    color_aug: bool = True        # False -> ablation "chỉ crop", không color distortion


def pretrain_simclr(splits: dict, cfg: SSLConfig, device, log_every: int = 5):
    # Gộp ảnh của mọi môi trường train; bỏ nhãn y -> tự giám sát
    x_all = torch.cat([env.x for env in splits["train"]]).to(device)
    encoder = build_encoder(cfg.hidden, cfg.rep_dim).to(device)
    projector = ProjectionHead(cfg.rep_dim, cfg.rep_dim, cfg.proj_dim).to(device)
    params = list(encoder.parameters()) + list(projector.parameters())
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = len(x_all) // cfg.batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs * steps_per_epoch)
    aug = SimCLRAugment(AugConfig(color=cfg.color_aug))

    history = []
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        encoder.train(); projector.train()
        perm = torch.randperm(len(x_all), device=device)
        total = 0.0
        for i in range(steps_per_epoch):
            xb = x_all[perm[i * cfg.batch_size:(i + 1) * cfg.batch_size]]
            v1, v2 = aug(xb), aug(xb)                               # hai "góc nhìn" của cùng một ảnh
            loss = nt_xent(projector(encoder(v1)), projector(encoder(v2)), cfg.temperature)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            total += loss.item()
        history.append({"epoch": epoch, "loss": total / steps_per_epoch})
        if epoch % log_every == 0 or epoch == 1 or epoch == cfg.epochs:
            print(f"  [SSL] epoch {epoch:3d}/{cfg.epochs}  NT-Xent = {total / steps_per_epoch:.4f}  "
                  f"({time.time() - t0:.0f}s)")
    return encoder, projector, history


# =============================================================================
# 2. Huấn luyện có giám sát: ERM / IRM / SSL+IRM / SSL+IRM+CL
# =============================================================================
@dataclass
class TrainConfig:
    method: str = "irm"                 # "erm" hoặc "irm"
    steps: int = 501                    # số bước full-batch (theo bài báo IRM gốc)
    lr: float = 4.9e-4
    l2_weight: float = 1.1e-3           # chuẩn L2 trên trọng số
    penalty_weight: float = 9.1e4       # λ của IRM (sau giai đoạn "ủ")
    anneal_steps: int = 190             # số bước đầu dùng λ = 1 (cho mô hình học đặc trưng trước)
    contrastive_weight: float = 0.0     # α: trọng số loss tương phản khi tinh chỉnh (0 = tắt)
    freeze_encoder: bool = False        # True -> chỉ học bộ phân loại tuyến tính trên biểu diễn SSL cố định
    contrastive_batch: int = 512
    temperature: float = 0.5
    hidden: int = 256
    rep_dim: int = 256
    eval_every: int = 50


def _l2(model) -> torch.Tensor:
    return sum(p.pow(2).sum() for n, p in model.named_parameters() if n.endswith("weight") and p.requires_grad)


def train_supervised(splits: dict, cfg: TrainConfig, device, encoder=None, projector=None,
                     aug_cfg: AugConfig = AugConfig(), verbose: bool = True):
    """encoder/projector != None -> khởi tạo từ mô hình SimCLR đã tiền huấn luyện."""
    enc = copy.deepcopy(encoder) if encoder is not None else build_encoder(cfg.hidden, cfg.rep_dim)
    model = Classifier(enc).to(device)
    if cfg.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    use_cl = cfg.contrastive_weight > 0 and not cfg.freeze_encoder
    params = [p for p in model.parameters() if p.requires_grad]
    if use_cl:
        projector = copy.deepcopy(projector) if projector is not None else ProjectionHead(cfg.rep_dim)
        projector = projector.to(device)
        params += list(projector.parameters())
        aug = SimCLRAugment(aug_cfg)
        x_pool = torch.cat([env.x for env in splits["train"]]).to(device)
    opt = torch.optim.Adam(params, lr=cfg.lr)

    train_envs = [(env.x.to(device), env.y.to(device)) for env in splits["train"]]
    history = []
    t0 = time.time()
    for step in range(cfg.steps):
        model.train()
        nlls, accs, pens = [], [], []
        for x, y in train_envs:                                   # tính rủi ro RIÊNG cho từng môi trường
            logits = model(x)
            nlls.append(F.binary_cross_entropy_with_logits(logits, y))
            accs.append(((logits > 0).float() == y).float().mean())
            pens.append(irm_penalty(logits, y))
        nll, pen = torch.stack(nlls).mean(), torch.stack(pens).mean()

        lam = (cfg.penalty_weight if step >= cfg.anneal_steps else 1.0) if cfg.method == "irm" else 0.0
        loss = nll + cfg.l2_weight * _l2(model) + lam * pen
        if lam > 1.0:
            loss = loss / lam                                     # giữ độ lớn gradient ổn định (như code gốc)

        cl = torch.tensor(0.0)
        if use_cl:                                                # regularizer tương phản trên batch con
            idx = torch.randint(0, len(x_pool), (cfg.contrastive_batch,), device=device)
            xb = x_pool[idx]
            cl = nt_xent(projector(model.encoder(aug(xb))), projector(model.encoder(aug(xb))), cfg.temperature)
            loss = loss + cfg.contrastive_weight * cl / max(lam, 1.0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % cfg.eval_every == 0 or step == cfg.steps - 1:
            rec = {"step": step, "nll": nll.item(), "train_acc": torch.stack(accs).mean().item(),
                   "penalty": pen.item(), "contrastive": cl.item(), "lambda": lam}
            for env in splits["test"]:                            # chỉ để THEO DÕI, không dùng để chọn mô hình
                rec[f"{env.name}_acc"] = float(((predict_proba(model, env.x) >= 0.5).float() == env.y)
                                               .float().mean())
            history.append(rec)
            if verbose:
                te = "  ".join(f"{k[:-4]}={v:.3f}" for k, v in rec.items() if k.startswith("test_"))
                print(f"  [{cfg.method.upper()}] step {step:4d}  nll={rec['nll']:.4f}  pen={rec['penalty']:.2e}  "
                      f"cl={rec['contrastive']:.3f}  train_acc={rec['train_acc']:.3f}  {te}  "
                      f"({time.time() - t0:.0f}s)")
    return model, history


def config_dict(*cfgs) -> dict:
    out = {}
    for c in cfgs:
        if c is not None:
            out[type(c).__name__] = asdict(c)
    return out
