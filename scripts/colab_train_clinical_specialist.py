from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

TIER_B_FORBIDDEN = frozenset({"mra_midas", "ddi", "ddi2"})


def _resolve_img_path(raw: object, project_root: Path) -> Optional[Path]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    s = str(raw).strip()
    if not s:
        return None
    p = Path(s)
    if p.exists():
        return p
    alt = project_root / s
    if alt.exists():
        return alt
    return None


def _build_tta_views(img: Image.Image, preprocess_fn) -> torch.Tensor:
    """8-view deterministic TTA: orig, hflip, vflip, rot90/180/270, center crops 88% & 80%."""
    w, h = img.size
    def _ccrop(frac: float) -> Image.Image:
        cw, ch = max(16, int(round(w * frac))), max(16, int(round(h * frac)))
        left = (w - cw) // 2
        top = (h - ch) // 2
        return img.crop((left, top, left + cw, top + ch)).resize((w, h), resample=Image.Resampling.BICUBIC)

    views = [
        img,
        img.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        img.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
        img.rotate(90),
        img.rotate(180),
        img.rotate(270),
        _ccrop(0.88),
        _ccrop(0.80),
    ]
    return torch.stack([preprocess_fn(v) for v in views], dim=0)


class ClinicalPhotoDataset(Dataset):
    def __init__(self, df: pd.DataFrame, preprocess_fn, project_root: Path, is_train: bool) -> None:
        self.df = df.reset_index(drop=True)
        self.preprocess_fn = preprocess_fn
        self.project_root = project_root
        self.is_train = is_train
        self.aug = (
            transforms.Compose(
                [
                    transforms.RandomResizedCrop(224, scale=(0.70, 1.0), ratio=(0.85, 1.15)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomRotation(degrees=30),
                    transforms.RandAugment(num_ops=2, magnitude=7),
                    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04),
                    transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.8))], p=0.30),
                ]
            )
            if is_train
            else None
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        p = _resolve_img_path(row["clin_image_path"], self.project_root)
        if p is None:
            raise FileNotFoundError(f"Missing clinical image for {row['lesion_uid']}: {row['clin_image_path']}")
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        if self.aug is not None:
            rgb = self.aug(rgb)
        return {
            "x": self.preprocess_fn(rgb),
            "y": torch.tensor(int(row["malignancy_binary"]), dtype=torch.long),
            "lesion_uid": str(row["lesion_uid"]),
            "dataset": str(row["source_dataset"]),
        }


class MixStyleRegularizer(nn.Module):
    """Feature-level MixStyle (Zhou et al., ICLR 2021) for illumination/site invariance."""

    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = p
        self.alpha = alpha
        self.eps = eps

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if (not self.training) or feat.size(0) < 2 or torch.rand(1).item() > self.p:
            return feat
        mu = feat.mean(dim=-1, keepdim=True)
        sig = (feat.var(dim=-1, keepdim=True) + self.eps).sqrt()
        x_norm = (feat - mu) / sig
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((feat.size(0), 1)).to(feat.device, feat.dtype)
        perm = torch.randperm(feat.size(0), device=feat.device)
        mu_mix = lam * mu + (1.0 - lam) * mu[perm]
        sig_mix = lam * sig + (1.0 - lam) * sig[perm]
        return x_norm * sig_mix + mu_mix


class ClinicalSpecialistHead(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.mixstyle = MixStyleRegularizer(p=0.5, alpha=0.1)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(0.25),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.head(self.mixstyle(feat)).squeeze(-1)


def _focal_bce_loss(logits: torch.Tensor, y: torch.Tensor, pos_weight: float, gamma: float = 2.0) -> torch.Tensor:
    yf = y.float()
    bce = F.binary_cross_entropy_with_logits(logits, yf, reduction="none")
    p = torch.sigmoid(logits)
    pt = yf * p + (1.0 - yf) * (1.0 - p)
    w = yf * pos_weight + (1.0 - yf) * 1.0
    return (w * ((1.0 - pt) ** gamma) * bce).mean()


def _fit_temp(logits: np.ndarray, y: np.ndarray) -> float:
    def _nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        p = np.clip(expit(logits / t), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize(_nll, x0=[0.0], method="BFGS")
    return float(np.clip(np.exp(res.x[0]), 0.1, 10.0))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train Tier-A-only illumination-invariant clinical specialist LoRA + 8-view TTA.")
    ap.add_argument("--project-root", type=Path, default=Path("."))
    ap.add_argument("--master-parquet", type=Path, default=Path("data/processed/master_index_clean_eval.parquet"))
    ap.add_argument("--out-parquet", type=Path, default=Path("data/processed/preds_clinical_specialist_tta.parquet"))
    ap.add_argument("--out-weights", type=Path, default=Path("data/weights/v2_clinical_specialist_dermfm_zero.pt"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="Verify LODO split purity, counts, and image transform pipeline locally without GPU training.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    root = args.project_root.resolve()
    mp = args.master_parquet if args.master_parquet.is_absolute() else root / args.master_parquet
    df = pd.read_parquet(mp)

    has_clin = df["clin_image_path"].notna() & (df["clin_image_path"].astype(str).str.strip() != "")
    train_df = df[(df["split"] == "train") & has_clin].reset_index(drop=True)
    val_df = df[(df["split"] == "val") & has_clin].reset_index(drop=True)
    eval_df = df[df["split"].isin(["val", "cal", "test"]) & has_clin].reset_index(drop=True)

    # HARD LODO PURITY ASSERTIONS: NEVER allow Tier B in train or val
    bad_tr = set(train_df["source_dataset"].str.lower()) & TIER_B_FORBIDDEN
    bad_va = set(val_df["source_dataset"].str.lower()) & TIER_B_FORBIDDEN
    assert not bad_tr, f"LODO VIOLATION: Tier B in clinical train: {bad_tr}"
    assert not bad_va, f"LODO VIOLATION: Tier B in clinical val: {bad_va}"

    print(
        f"[Clinical Specialist] Tier-A train={len(train_df)} {train_df['source_dataset'].value_counts().to_dict()} | "
        f"val={len(val_df)} {val_df['source_dataset'].value_counts().to_dict()} | eval_tta={len(eval_df)}",
        flush=True,
    )

    if args.dry_run:
        # Smoke-test 8-view TTA tensor shape & MixStyle head on synthetic image
        dummy = Image.fromarray(np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8))
        prep = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
        tta = _build_tta_views(dummy, prep)
        assert tta.shape == (8, 3, 224, 224), f"Bad TTA shape: {tta.shape}"
        head = ClinicalSpecialistHead(embed_dim=16).train()
        out = head(torch.randn(4, 16))
        assert out.shape == (4,) and torch.isfinite(out).all()
        print("[DRY-RUN PASS] LODO purity verified, 8-view TTA shape=(8,3,224,224), MixStyle head OK.", flush=True)
        return 0

    from backend.core.schemas import BackboneId
    from backend.models.backbone_adapter import BackboneAdapter

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Using device={device}, bf16={use_bf16}", flush=True)

    bb = BackboneAdapter(BackboneId.DERMFM_ZERO, pretrained=True, image_size=224, device=device)
    bb.apply_lora(lora_r=args.lora_r, lora_alpha=args.lora_alpha, target_modules=["qkv", "proj"])
    head = ClinicalSpecialistHead(embed_dim=bb.embed_dim).to(device)

    ds_tr = ClinicalPhotoDataset(train_df, bb.preprocess, root, is_train=True)
    ds_va = ClinicalPhotoDataset(val_df, bb.preprocess, root, is_train=False)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    pos_n = int(train_df["malignancy_binary"].sum())
    neg_n = int(len(train_df) - pos_n)
    pos_weight = float(np.clip(neg_n / max(1, pos_n), 0.5, 4.0))
    params = [p for p in bb.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    best_auc = -1.0
    best_state: dict[str, Any] = {}
    t0 = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        bb.train()
        head.train()
        losses = []
        for step_i, batch in enumerate(dl_tr, start=1):
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                feat, _ = bb.encode_image(x)
                logits = head(feat)
                loss = _focal_bce_loss(logits, y, pos_weight=pos_weight, gamma=2.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
            if epoch == 1 and step_i in (1, 25, 75, 125):
                print(f"  [ep1 step {step_i}/{len(dl_tr)}] loss={losses[-1]:.4f} elapsed={time.monotonic()-t0:.1f}s", flush=True)
        sched.step()

        bb.eval()
        head.eval()
        v_logits, v_y = [], []
        with torch.no_grad():
            for batch in dl_va:
                x = batch["x"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    feat, _ = bb.encode_image(x)
                    logits = head(feat)
                v_logits.append(logits.float().cpu().numpy())
                v_y.append(batch["y"].numpy())
        vl = np.concatenate(v_logits)
        vy = np.concatenate(v_y)
        v_auc = float(roc_auc_score(vy, vl))
        print(f"Epoch {epoch:02d}/{args.epochs} | loss={np.mean(losses):.4f} | val_AUROC={v_auc:.4f} | elapsed={time.monotonic()-t0:.1f}s", flush=True)
        if v_auc > best_auc:
            best_auc = v_auc
            best_state = {
                "lora": bb.extract_lora_state_dict(),
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                "val_logits": vl,
                "val_y": vy,
                "epoch": epoch,
            }

    # Restore best checkpoint & fit post-hoc val temperature
    bb.load_lora_state_dict(best_state["lora"], lora_r=args.lora_r, lora_alpha=args.lora_alpha, target_modules=["qkv", "proj"])
    head.load_state_dict(best_state["head"], strict=True)
    bb.eval()
    head.eval()
    temp = _fit_temp(best_state["val_logits"], best_state["val_y"])
    print(f"Best epoch={best_state['epoch']} val_AUROC={best_auc:.4f} temperature={temp:.4f}", flush=True)

    # 8-view TTA inference across ALL clinical-bearing val/cal/test rows
    out_rows = []
    t_tta = time.monotonic()
    with torch.no_grad():
        for i, r in enumerate(eval_df.itertuples(index=False)):
            p = _resolve_img_path(r.clin_image_path, root)
            if p is None:
                continue
            with Image.open(p) as im:
                rgb = im.convert("RGB")
            views = _build_tta_views(rgb, bb.preprocess).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                feats, _ = bb.encode_image(views)
                logits_8 = head(feats).float().cpu().numpy()
            mean_logit = float(np.mean(logits_8))
            p_orig = float(expit(logits_8[0] / temp))
            p_tta = float(expit(mean_logit / temp))
            out_rows.append(
                {
                    "lesion_uid": str(r.lesion_uid),
                    "split": str(r.split),
                    "source_dataset": str(r.source_dataset),
                    "modality": str(r.modality),
                    "logit_orig": float(logits_8[0]),
                    "logit_tta_mean": mean_logit,
                    "logit_tta_std": float(np.std(logits_8)),
                    "p_mal_orig": p_orig,
                    "p_mal_clin_spec_tta": p_tta,
                }
            )
            if (i + 1) % 500 == 0 or (i + 1) == len(eval_df):
                print(f"  8-view TTA [{i+1}/{len(eval_df)}] elapsed={time.monotonic()-t_tta:.1f}s", flush=True)

    out_p = args.out_parquet if args.out_parquet.is_absolute() else root / args.out_parquet
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out_rows).to_parquet(out_p, index=False)

    w_p = args.out_weights if args.out_weights.is_absolute() else root / args.out_weights
    w_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone_id": "dermfm_zero",
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "backbone_lora_state_dict": best_state["lora"],
            "head_state_dict": best_state["head"],
            "temperature": temp,
            "best_val_auroc": best_auc,
            "best_epoch": best_state["epoch"],
            "trained_on": "tier_a_clinical_views_only",
        },
        w_p,
    )
    print(f"Saved {out_p} ({len(out_rows)} rows) and {w_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
