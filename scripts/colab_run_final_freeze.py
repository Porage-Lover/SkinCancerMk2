#!/usr/bin/env python3
"""Final Feature-Freeze Colab A100 Suite (1 seed, identical train_multiview.py loop).

Runs strictly matched causal ablations + same-runtime 2x2 MedGemma-4B hygiene check:
  1. arm0_pure_binary        : Pure Binary BCE (lambda_11=0, lambda_cons=0, lambda_qc=0, lambda_concept=0, w_mel=1)
                               with EXACT train_multiview.py 1-epoch linear LR warmup + cosine decay.
  2. arm1_binary_concepts    : Binary BCE + Live Auxiliary Concepts (lambda_11=0, lambda_cons=0,
                               KEEPING 0.2*loss_qc + 0.3*loss_concept + exact 1-epoch warmup).
                               Cleanly isolates 11-class supervision (lambda_11) from MONET/Derm7pt/BRAAFF.
  3. arm2_mel_weighted_binary: Melanoma-Upweighted Pure Binary BCE (w_mel=10 on dx_11class=='mel',
                               lambda_11=0, lambda_cons=0, lambda_qc=0, lambda_concept=0 + exact 1-epoch warmup).
                               Tests whether simple melanoma class-reweighting fixes collapse without 11-class labels.
  4. arm3_biopsy_only_head11 : Full Co-Trained Multi-Task (compute_dual_stream_loss + 0.2*loss_qc + 0.3*loss_concept)
                               trained strictly on biopsy_proven==True Tier-A training rows (4,379 vs 5,287).
  5. medgemma_2x2            : Same-runtime matched 2x2 MedGemma-4B-IT LoRA check ({256, 448} x {orig_mod, fixed_mod})
                               in a single CUDA bfloat16 process (zero cross-run drift).

For ALL four encoder arms, extracts BOTH:
  - eval()-mode frozen 11-class linear probe (for reference)
  - 5x Monte Carlo modality-dropout-matched (p=0.35, exact DualViewFusionNet.apply_modality_dropout)
    frozen 11-class linear probe (eliminating the eval-mode modality-dropout asymmetry).

Strict LODO firewall: External Tier-B archives (MRA-MIDAS, DDI, DDI-2) NEVER enter training,
validation, or linear probe fitting.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

TIER_A_DS = {"milk10k", "bald", "derm7pt", "pad_ufes_20"}
TIER_B_DS = {"mra_midas", "ddi", "ddi2"}
ALL_BACKBONES = ["dermfm_zero", "dermlip_panderm", "dinov2_vitb14"]
ALL_ARMS = [
    "arm0_pure_binary",
    "arm1_binary_concepts",
    "arm2_mel_weighted_binary",
    "arm3_biopsy_only_head11",
]

YES_VARIANTS = ["Yes", "yes", "YES", " Yes", " yes", " YES"]
NO_VARIANTS = ["No", "no", "NO", " No", " no", " NO"]


def _resolve_primary_image_and_view(row: Any, root: Path) -> tuple[Path, str]:
    """Return (image_path, actual_view_str ['dermoscopic' or 'clinical'])."""
    for col, view_str in [("derm_image_path", "dermoscopic"), ("clin_image_path", "clinical")]:
        v = getattr(row, col, None)
        if v is None or (isinstance(v, float) and np.isnan(v)) or not str(v).strip():
            continue
        p = Path(str(v))
        if p.exists():
            return p, view_str
        cand = root / str(v)
        if cand.exists():
            return cand, view_str
    raise FileNotFoundError(f"No valid image found for {getattr(row, 'lesion_uid', 'unknown')}")


def _load_pil(path: Path, max_side: int, force_square: bool = False) -> Image.Image:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if force_square:
            return rgb.resize((max_side, max_side), Image.Resampling.BICUBIC)
        w, h = rgb.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BICUBIC)
        return rgb


def _build_p1_prompt(row: Any, modality_str: str) -> str:
    age = getattr(row, "age_years", None)
    age_s = f"{float(age):.0f}" if (age is not None and not (isinstance(age, float) and np.isnan(age))) else "unknown"
    sex_s = str(getattr(row, "sex", "unknown") or "unknown")
    site_s = str(getattr(row, "anatomical_site", "unknown") or "unknown")
    return (
        f"You are a board-certified dermatologist. Patient age={age_s}, sex={sex_s}, "
        f"anatomical_site={site_s}, modality={modality_str}. "
        "Based on the visual morphology and patient context, is this skin lesion histopathologically "
        "malignant (skin cancer, including melanoma, basal cell carcinoma, squamous cell carcinoma, "
        "or actinic keratosis/intraepidermal carcinoma) rather than benign? "
        "Answer with strictly one word: Yes or No."
    )


def _get_disjoint_yes_no_ids(tokenizer: Any) -> tuple[list[int], list[int]]:
    def _collect(variants: list[str]) -> list[int]:
        out: list[int] = []
        for s in variants:
            ids = tokenizer.encode(s, add_special_tokens=False)
            if len(ids) == 1 and int(ids[0]) not in out:
                out.append(int(ids[0]))
        return out

    yes_ids = _collect(YES_VARIANTS)
    no_ids = [i for i in _collect(NO_VARIANTS) if i not in yes_ids]
    assert yes_ids and no_ids, f"Empty Yes/No token sets: yes={yes_ids}, no={no_ids}"
    return yes_ids, no_ids


def _fit_temp_1d(logits: np.ndarray, y: np.ndarray) -> float:
    def _nll(t: float) -> float:
        p = np.clip(expit(logits / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def _fit_temp_mc(logits_11: np.ndarray, y_11: np.ndarray) -> float:
    valid = y_11 >= 0
    if valid.sum() < 20:
        return 1.0
    lv = logits_11[valid]
    yv = y_11[valid].astype(int)

    def _nll(t: float) -> float:
        scaled = lv / t
        lse = logsumexp(scaled, axis=1)
        return float(-np.mean(scaled[np.arange(len(yv)), yv] - lse))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def _extract_backbone_features(
    backbone: Any,
    df_split: pd.DataFrame,
    batch_size: int,
    nw: int,
    dev: torch.device,
    amp_dtype: Optional[torch.dtype],
    MasterIndexDataset: Any,
    encode_active_views: Any,
) -> dict[str, torch.Tensor]:
    """Encode all images ONCE on frozen backbone, caching derm_cls/clin_cls + metadata on CPU."""
    ds = MasterIndexDataset(df_split, preprocess_fn=backbone.preprocess, is_train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=(dev.type == "cuda"))
    backbone.eval()
    buf: dict[str, list[torch.Tensor]] = {
        "derm_cls": [],
        "clin_cls": [],
        "modality_mask": [],
        "age_norm": [],
        "sex_id": [],
        "site_id": [],
        "domain_id": [],
    }
    with torch.inference_mode():
        for batch in loader:
            mod_mask = batch["modality_mask"].to(dev, non_blocking=True)
            derm_cls, clin_cls = encode_active_views(
                backbone,
                batch["x_derm"].to(dev, non_blocking=True),
                batch["x_clin"].to(dev, non_blocking=True),
                mod_mask,
                dev,
                amp_dtype,
            )
            buf["derm_cls"].append(derm_cls.float().cpu())
            buf["clin_cls"].append(clin_cls.float().cpu())
            buf["modality_mask"].append(batch["modality_mask"].float().cpu())
            buf["age_norm"].append(batch["age_norm"].float().cpu())
            buf["sex_id"].append(batch["sex_id"].long().cpu())
            buf["site_id"].append(batch["site_id"].long().cpu())
            buf["domain_id"].append(batch["domain_id"].long().cpu())
    return {k: torch.cat(v, dim=0) for k, v in buf.items()}


def _run_fusion_cached(
    fusion: Any,
    feats: dict[str, torch.Tensor],
    dev: torch.device,
    apply_mod_drop: bool = False,
    mod_drop_p: float = 0.35,
    rng: Optional[torch.Generator] = None,
    chunk: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run frozen fusion over cached backbone features, optionally applying exact p=0.35 modality dropout."""
    fusion.eval()
    n = feats["derm_cls"].shape[0]
    lm_list, l11_list, z_list = [], [], []
    with torch.inference_mode():
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            mod_m = feats["modality_mask"][s:e].clone()
            if apply_mod_drop and mod_drop_p > 0.0:
                both = (mod_m[:, 0] > 0.5) & (mod_m[:, 1] > 0.5)
                if torch.any(both):
                    probs = torch.rand(mod_m.shape[0], generator=rng)
                    drop_rows = both & (probs < mod_drop_p)
                    if torch.any(drop_rows):
                        drop_derm = torch.rand(mod_m.shape[0], generator=rng) < 0.5
                        mod_m[drop_rows & drop_derm, 0] = 0.0
                        mod_m[drop_rows & (~drop_derm), 1] = 0.0
            out = fusion(
                derm_cls=feats["derm_cls"][s:e].to(dev),
                clin_cls=feats["clin_cls"][s:e].to(dev),
                modality_mask=mod_m.to(dev),
                age_norm=feats["age_norm"][s:e].to(dev),
                sex_id=feats["sex_id"][s:e].to(dev),
                site_id=feats["site_id"][s:e].to(dev),
                domain_id=feats["domain_id"][s:e].to(dev),
            )
            lm_list.append(out["logits_mal"].float().cpu().numpy())
            l11_list.append(out["logits_11class"].float().cpu().numpy())
            z_list.append(out["z_joint"].float().cpu().numpy())
    return (
        np.concatenate(lm_list, axis=0),
        np.concatenate(l11_list, axis=0),
        np.concatenate(z_list, axis=0),
    )


def _fit_probe_and_predict(
    z_tr: np.ndarray,
    y11_tr: np.ndarray,
    z_eval: np.ndarray,
    mel_idx: int,
    mal11_indices: list[int],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probe = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    probe.fit(z_tr, y11_tr)
    raw = probe.decision_function(z_eval)
    classes = list(probe.classes_)
    if raw.ndim == 1:
        raw = np.stack([-raw, raw], axis=1)
    full_logits = np.full((len(z_eval), 11), -20.0, dtype=np.float64)
    for ci, cls_id in enumerate(classes):
        full_logits[:, int(cls_id)] = raw[:, ci]
    probs = softmax(full_logits, axis=1)
    return (
        full_logits[:, mel_idx].astype(np.float64),
        probs[:, mel_idx].astype(np.float64),
        probs[:, mal11_indices].sum(axis=1).astype(np.float64),
    )


def run_encoder_arm(
    arm_name: str,
    root: Path,
    master_parquet: Path,
    out_dir: Path,
    backbones: list[str],
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 3e-4,
    lora_lr: float = 1e-4,
    lora_r: int = 16,
    mc_passes: int = 5,
    seed: int = 42,
    limit: Optional[int] = None,
) -> None:
    """Train one strictly matched 3-backbone LoRA arm using the EXACT train_multiview.py recipe."""
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from backend.core.schemas import BackboneId
    from backend.models.backbone_adapter import BackboneAdapter
    from backend.models.concept_head import ConceptRouter
    from backend.models.dual_stream import (
        DX11_TO_INDEX,
        DualViewFusionNet,
        MALIGNANT_11_INDICES,
        compute_dual_stream_loss,
    )
    from backend.models.qc_artifact_gate import QCArtifactMLP, compute_qc_mlp_loss
    from scripts.train_multiview import MasterIndexDataset, _clone_cpu_state, encode_active_views

    out_dir.mkdir(parents=True, exist_ok=True)
    final_pq = out_dir / f"{arm_name}_predictions.parquet"
    if limit is None and final_pq.exists():
        prev = pd.read_parquet(final_pq)
        if len(prev) >= 10000:
            print(f"\n[{arm_name} SKIP] Already completed: {final_pq} ({len(prev)} rows)", flush=True)
            return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if dev.type == "cuda" else None)
    )

    df = pd.read_parquet(master_parquet).copy()
    for col in ("derm_image_path", "clin_image_path"):
        if col in df.columns:
            def _fix(v: Any) -> Any:
                if v is None or (isinstance(v, float) and np.isnan(v)) or not str(v).strip():
                    return v
                p = Path(str(v))
                if p.exists():
                    return str(p)
                cand = root / str(v)
                return str(cand) if cand.exists() else str(v)
            df[col] = df[col].map(_fix)

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()

    # Arm 3: strictly biopsy_proven == True Tier-A training lesions
    if arm_name == "arm3_biopsy_only_head11":
        train_df = train_df[train_df["biopsy_proven"].fillna(False).astype(bool)].copy()

    # Hard LODO firewall assertions
    assert set(train_df["source_dataset"].unique()).issubset(TIER_A_DS), "LEAKAGE: Tier-B in train!"
    assert set(val_df["source_dataset"].unique()).issubset(TIER_A_DS), "LEAKAGE: Tier-B in val!"
    assert not (set(train_df["source_dataset"].unique()) & TIER_B_DS)
    assert len(set(train_df["patient_uid"]) & set(df[df["split"] == "test"]["patient_uid"])) == 0

    if limit is not None:
        # Ensure smoke subset includes both classes and melanoma
        mel_rows = train_df[train_df["dx_11class"].astype(str).str.lower() == "mel"].head(max(4, limit // 4))
        oth_rows = train_df[train_df["dx_11class"].astype(str).str.lower() != "mel"].head(max(12, limit - len(mel_rows)))
        train_df = pd.concat([mel_rows, oth_rows], ignore_index=True)
        val_df = val_df.head(max(16, limit)).copy()
        eval_df = df[df["split"].isin(["train", "val", "cal", "test"])].groupby("split", group_keys=False).head(max(24, limit)).copy()
        epochs = 1
        mc_passes = 2
    else:
        eval_df = df[df["split"].isin(["train", "val", "cal", "test"])].copy()

    val_to_idx = {str(k.value).strip().lower(): int(v) for k, v in DX11_TO_INDEX.items()}
    mel_idx = int(val_to_idx["mel"])
    mal11_indices = list(MALIGNANT_11_INDICES)

    use_concepts = arm_name in ("arm1_binary_concepts", "arm3_biopsy_only_head11")
    use_head11_loss = arm_name == "arm3_biopsy_only_head11"
    w_mel_train = 10.0 if arm_name == "arm2_mel_weighted_binary" else 1.0

    y11_eval = np.array([
        val_to_idx[str(v).strip().lower()]
        if (pd.notna(v) and str(v).strip().lower() in val_to_idx)
        else -1
        for v in eval_df["dx_11class"]
    ], dtype=np.int64)
    if arm_name == "arm3_biopsy_only_head11":
        tr_probe_mask = (
            (eval_df["split"].to_numpy() == "train")
            & (eval_df["biopsy_proven"].fillna(False).to_numpy().astype(bool))
            & (y11_eval >= 0)
        )
    else:
        tr_probe_mask = (eval_df["split"].to_numpy() == "train") & (y11_eval >= 0)

    v_clean_mask = (
        (eval_df["split"].to_numpy() == "val")
        & (eval_df["biopsy_proven"].fillna(False).to_numpy().astype(bool))
        & (eval_df["anatomical_domain"].to_numpy() != "OUT_OF_SCOPE_NAIL_MUCOSAL")
    )

    per_bb_frames: dict[str, pd.DataFrame] = {}

    for bb_name in backbones:
        ckpt_pred_p = out_dir / f"_ckpt_{arm_name}_{bb_name}.parquet"
        ckpt_pt_p = out_dir / f"{arm_name}_{bb_name}.pt"
        if limit is None and ckpt_pred_p.exists():
            prev = pd.read_parquet(ckpt_pred_p)
            if len(prev) == len(eval_df):
                print(f"\n[{arm_name} SKIP] Reusing {ckpt_pred_p} ({len(prev)} rows)", flush=True)
                per_bb_frames[bb_name] = prev
                continue

        torch.manual_seed(seed)
        np.random.seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        print(
            f"\n[{arm_name}] Training {bb_name} | n_train={len(train_df)} | epochs={epochs} | "
            f"use_head11={use_head11_loss} | use_concepts={use_concepts} | w_mel={w_mel_train} | exact 1-ep warmup",
            flush=True,
        )
        bb_id = BackboneId(bb_name)
        backbone = BackboneAdapter(backbone_id=bb_id, pretrained=True, device=dev)
        for p in backbone.parameters():
            p.requires_grad = False
        backbone.apply_lora(lora_r=lora_r)

        fusion = DualViewFusionNet(backbone_dim=backbone.embed_dim).to(dev)
        qc_mlp = QCArtifactMLP(embed_dim=backbone.embed_dim).to(dev)
        concepts = ConceptRouter(embed_dim=backbone.embed_dim).to(dev)

        if not use_head11_loss:
            for p in fusion.head_11class.parameters():
                p.requires_grad = False
        if not use_concepts:
            for p in qc_mlp.parameters():
                p.requires_grad = False
            for p in concepts.parameters():
                p.requires_grad = False

        nw = 0 if limit is not None else min(4, os.cpu_count() or 2)
        pin_mem = dev.type == "cuda"
        train_ds = MasterIndexDataset(train_df, preprocess_fn=backbone.preprocess, is_train=True)
        val_ds = MasterIndexDataset(val_df, preprocess_fn=backbone.preprocess, is_train=False)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=pin_mem, persistent_workers=(nw > 0))
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=pin_mem, persistent_workers=(nw > 0))

        head_params = [p for p in list(fusion.parameters()) + list(qc_mlp.parameters()) + list(concepts.parameters()) if p.requires_grad]
        lora_params = [p for p in backbone.parameters() if p.requires_grad]
        all_trainable = head_params + lora_params
        optimizer = torch.optim.AdamW(
            [{"params": head_params, "lr": lr}, {"params": lora_params, "lr": lora_lr}],
            lr=lr,
            weight_decay=1e-2,
        )

        # EXACT train_multiview.py 1-epoch linear LR warmup (0.1 -> 1.0) + cosine decay (1.0 -> 0.05)
        opt_steps_per_epoch = max(len(train_loader), 1)
        total_steps = max(epochs * opt_steps_per_epoch, 1)
        warmup_steps = min(opt_steps_per_epoch, total_steps)

        def _lr_lambda(step_idx: int) -> float:
            if warmup_steps > 1 and step_idx < warmup_steps:
                return 0.1 + 0.9 * (float(step_idx + 1) / float(warmup_steps))
            denom = max(total_steps - warmup_steps, 1)
            progress = min(max(float(step_idx - warmup_steps) / float(denom), 0.0), 1.0)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

        best_score = -float("inf")
        best_snap: Optional[dict[str, Any]] = None
        t0 = time.monotonic()

        for ep in range(1, epochs + 1):
            fusion.train()
            qc_mlp.train()
            concepts.train()
            backbone.train()
            loss_sum = 0.0

            for batch in train_loader:
                mod_mask = batch["modality_mask"].to(dev, non_blocking=pin_mem)
                derm_cls, clin_cls = encode_active_views(
                    backbone,
                    batch["x_derm"].to(dev, non_blocking=pin_mem),
                    batch["x_clin"].to(dev, non_blocking=pin_mem),
                    mod_mask,
                    dev,
                    amp_dtype,
                )
                out = fusion(
                    derm_cls=derm_cls,
                    clin_cls=clin_cls,
                    modality_mask=mod_mask,
                    age_norm=batch["age_norm"].to(dev, non_blocking=pin_mem),
                    sex_id=batch["sex_id"].to(dev, non_blocking=pin_mem),
                    site_id=batch["site_id"].to(dev, non_blocking=pin_mem),
                    domain_id=batch["domain_id"].to(dev, non_blocking=pin_mem),
                )
                y_mal = batch["y_mal"].to(dev, non_blocking=pin_mem).long()
                y_11 = batch["y_11class"].to(dev, non_blocking=pin_mem).long()

                if use_head11_loss:
                    loss = compute_dual_stream_loss(out["logits_mal"], out["logits_11class"], y_mal, y_11)
                elif w_mel_train > 1.0:
                    per_sample = F.cross_entropy(out["logits_mal"], y_mal, reduction="none")
                    sample_w = torch.where(y_11 == mel_idx, torch.full_like(per_sample, w_mel_train), torch.ones_like(per_sample))
                    loss = (per_sample * sample_w).sum() / sample_w.sum().clamp_min(1.0)
                else:
                    loss = F.cross_entropy(out["logits_mal"], y_mal)

                if use_concepts:
                    has_derm = mod_mask[:, 0:1] > 0.5
                    primary_emb = torch.where(has_derm, derm_cls, clin_cls)
                    qc_logits = qc_mlp(primary_emb, batch["modality_onehot"].to(dev, non_blocking=pin_mem))
                    loss_qc = compute_qc_mlp_loss(
                        qc_logits,
                        batch["monet_target"].to(dev, non_blocking=pin_mem),
                        batch["monet_mask"].to(dev, non_blocking=pin_mem),
                        batch["ruler_target"].to(dev, non_blocking=pin_mem),
                        batch["has_ruler_label"].to(dev, non_blocking=pin_mem),
                    )
                    loss_concept = torch.tensor(0.0, device=dev)
                    derm_active = mod_mask[:, 0] > 0.5
                    if torch.any(derm_active):
                        d7_mask = batch["d7_mask"].to(dev, non_blocking=pin_mem)[derm_active]
                        if torch.any(d7_mask > 0.5):
                            d7_logits = concepts.derm7pt(derm_cls[derm_active])
                            bce_d7 = F.binary_cross_entropy_with_logits(
                                d7_logits, batch["d7_target"].to(dev, non_blocking=pin_mem)[derm_active], reduction="none"
                            )
                            loss_concept = loss_concept + (bce_d7 * d7_mask).sum() / d7_mask.sum().clamp_min(1.0)
                        br_mask = batch["braaff_mask"].to(dev, non_blocking=pin_mem)[derm_active]
                        if torch.any(br_mask > 0.5):
                            br_logits = concepts.braaff(derm_cls[derm_active])
                            bce_br = F.binary_cross_entropy_with_logits(
                                br_logits, batch["braaff_target"].to(dev, non_blocking=pin_mem)[derm_active], reduction="none"
                            )
                            loss_concept = loss_concept + (bce_br * br_mask).sum() / br_mask.sum().clamp_min(1.0)
                    loss = loss + 0.2 * loss_qc + 0.3 * loss_concept

                optimizer.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
                    optimizer.step()
                scheduler.step()
                loss_sum += float(loss.item())

            # Validation (exact train_multiview.py AUROC selection)
            fusion.eval()
            backbone.eval()
            v_logits, v_y = [], []
            with torch.inference_mode():
                for batch in val_loader:
                    mod_mask = batch["modality_mask"].to(dev, non_blocking=pin_mem)
                    derm_cls, clin_cls = encode_active_views(
                        backbone,
                        batch["x_derm"].to(dev, non_blocking=pin_mem),
                        batch["x_clin"].to(dev, non_blocking=pin_mem),
                        mod_mask,
                        dev,
                        amp_dtype,
                    )
                    out = fusion(
                        derm_cls=derm_cls,
                        clin_cls=clin_cls,
                        modality_mask=mod_mask,
                        age_norm=batch["age_norm"].to(dev, non_blocking=pin_mem),
                        sex_id=batch["sex_id"].to(dev, non_blocking=pin_mem),
                        site_id=batch["site_id"].to(dev, non_blocking=pin_mem),
                        domain_id=batch["domain_id"].to(dev, non_blocking=pin_mem),
                    )
                    v_logits.append(out["logits_mal"].float().cpu())
                    v_y.append(batch["y_mal"].cpu())
            cat_vl = torch.cat(v_logits, dim=0)
            cat_vy = torch.cat(v_y, dim=0).numpy()
            vp = torch.softmax(cat_vl, dim=-1)[:, 1].numpy()
            v_auc = float(roc_auc_score(cat_vy, vp)) if len(np.unique(cat_vy)) >= 2 else 0.5
            print(f"  [{arm_name}/{bb_name}] ep {ep}/{epochs} loss={loss_sum/max(1,len(train_loader)):.4f} val_auc={v_auc:.4f} ({time.monotonic()-t0:.1f}s)", flush=True)
            if v_auc >= best_score:
                best_score = v_auc
                best_snap = {
                    "fusion": _clone_cpu_state(fusion),
                    "lora": backbone.extract_lora_state_dict(),
                }

        assert best_snap is not None
        fusion.load_state_dict(best_snap["fusion"], strict=True)
        backbone.vision_model.load_state_dict(best_snap["lora"], strict=False)

        if limit is None:
            torch.save(
                {
                    "arm_name": arm_name,
                    "backbone_id": bb_name,
                    "backbone_dim": backbone.embed_dim,
                    "lora_r": lora_r,
                    "fusion_state_dict": best_snap["fusion"],
                    "backbone_lora_state_dict": best_snap["lora"],
                },
                ckpt_pt_p,
            )

        # Encode all eval_df images ONCE on frozen backbone
        feats_eval = _extract_backbone_features(
            backbone, eval_df, batch_size=64, nw=nw, dev=dev, amp_dtype=amp_dtype,
            MasterIndexDataset=MasterIndexDataset, encode_active_views=encode_active_views,
        )
        # Deterministic eval()-mode fusion pass
        lm_eval, l11_eval, z_eval = _run_fusion_cached(fusion, feats_eval, dev=dev, apply_mod_drop=False)
        bin_logit_diff = (lm_eval[:, 1] - lm_eval[:, 0]).astype(np.float64)

        # 1) Standard eval()-mode frozen 11-class probe
        assert tr_probe_mask.sum() >= (4 if limit else 3500), f"Too few train probe rows: {tr_probe_mask.sum()}"
        l_mel_evalprobe, p_mel_evalprobe, p_mal11_evalprobe = _fit_probe_and_predict(
            z_eval[tr_probe_mask], y11_eval[tr_probe_mask], z_eval, mel_idx, mal11_indices, seed=seed
        )

        # 2) Modality-dropout-matched (p=0.35, 5x MC passes) frozen 11-class probe
        tr_indices = np.where(tr_probe_mask)[0]
        feats_tr_only = {k: v[tr_indices] for k, v in feats_eval.items()}
        y11_tr_only = y11_eval[tr_indices]
        z_mc_list, y_mc_list = [], []
        gen = torch.Generator().manual_seed(seed)
        for _ in range(mc_passes):
            _, _, z_mc = _run_fusion_cached(
                fusion, feats_tr_only, dev=dev, apply_mod_drop=True, mod_drop_p=0.35, rng=gen
            )
            z_mc_list.append(z_mc)
            y_mc_list.append(y11_tr_only)
        z_tr_mc = np.concatenate(z_mc_list, axis=0)
        y_tr_mc = np.concatenate(y_mc_list, axis=0)
        l_mel_mcprobe, p_mel_mcprobe, p_mal11_mcprobe = _fit_probe_and_predict(
            z_tr_mc, y_tr_mc, z_eval, mel_idx, mal11_indices, seed=seed
        )

        # Scalar validation temperature on clean biopsy-proven in-scope val rows
        t_bin = (
            _fit_temp_1d(bin_logit_diff[v_clean_mask], eval_df.loc[v_clean_mask, "malignancy_binary"].to_numpy().astype(float))
            if v_clean_mask.sum() >= 10
            else 1.0
        )

        bb_dict: dict[str, Any] = {
            "lesion_uid": eval_df["lesion_uid"].astype(str).to_numpy(),
            "split": eval_df["split"].astype(str).to_numpy(),
            "source_dataset": eval_df["source_dataset"].astype(str).to_numpy(),
            "malignancy_binary": eval_df["malignancy_binary"].to_numpy().astype(int),
            "is_val_clean": v_clean_mask.astype(bool),
            f"bin_logit_{bb_name}": bin_logit_diff,
            f"p_bin_{bb_name}": expit(bin_logit_diff / t_bin),
            f"t_bin_{bb_name}": float(t_bin),
            f"l_mel_evalprobe_{bb_name}": l_mel_evalprobe,
            f"p_mal11_evalprobe_{bb_name}": p_mal11_evalprobe,
            f"l_mel_mcprobe_{bb_name}": l_mel_mcprobe,
            f"p_mel_mcprobe_{bb_name}": p_mel_mcprobe,
            f"p_mal11_mcprobe_{bb_name}": p_mal11_mcprobe,
        }
        # For Arm 3 (co-trained Head-11), also save native head_11class outputs
        if use_head11_loss:
            t11 = _fit_temp_mc(l11_eval[v_clean_mask], y11_eval[v_clean_mask])
            p11 = softmax(l11_eval / t11, axis=1)
            bb_dict[f"h11_l_mel_{bb_name}"] = l11_eval[:, mel_idx].astype(np.float64)
            bb_dict[f"h11_p_mal_{bb_name}"] = p11[:, mal11_indices].sum(axis=1).astype(np.float64)
            bb_dict[f"h11_t11_{bb_name}"] = float(t11)
            for ci in range(11):
                bb_dict[f"h11_z{ci}_{bb_name}"] = l11_eval[:, ci].astype(np.float64)

        bb_out = pd.DataFrame(bb_dict)
        if limit is None:
            bb_out.to_parquet(ckpt_pred_p, index=False)
        per_bb_frames[bb_name] = bb_out

        del backbone, fusion, qc_mlp, concepts, feats_eval, feats_tr_only
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Merge all backbones and form equal-logit ensemble
    base_cols = ["lesion_uid", "split", "source_dataset", "malignancy_binary", "is_val_clean"]
    merged = per_bb_frames[backbones[0]].copy()
    for bb_name in backbones[1:]:
        extra = [c for c in per_bb_frames[bb_name].columns if c not in base_cols]
        merged = merged.merge(per_bb_frames[bb_name][["lesion_uid"] + extra], on="lesion_uid", how="inner")

    v_mask = merged["is_val_clean"].to_numpy().astype(bool)
    eq_bin_logit = np.mean([merged[f"bin_logit_{b}"].to_numpy() for b in backbones], axis=0)
    t_eq = _fit_temp_1d(eq_bin_logit[v_mask], merged.loc[v_mask, "malignancy_binary"].to_numpy().astype(float)) if v_mask.sum() >= 10 else 1.0
    merged["bin_logit_eq"] = eq_bin_logit
    merged["p_bin_eq"] = expit(eq_bin_logit / t_eq)
    merged["t_bin_eq"] = float(t_eq)
    merged["l_mel_evalprobe_eq"] = np.mean([merged[f"l_mel_evalprobe_{b}"].to_numpy() for b in backbones], axis=0)
    merged["p_mal11_evalprobe_eq"] = np.mean([merged[f"p_mal11_evalprobe_{b}"].to_numpy() for b in backbones], axis=0)
    merged["l_mel_mcprobe_eq"] = np.mean([merged[f"l_mel_mcprobe_{b}"].to_numpy() for b in backbones], axis=0)
    merged["p_mel_mcprobe_eq"] = np.mean([merged[f"p_mel_mcprobe_{b}"].to_numpy() for b in backbones], axis=0)
    merged["p_mal11_mcprobe_eq"] = np.mean([merged[f"p_mal11_mcprobe_{b}"].to_numpy() for b in backbones], axis=0)

    if use_head11_loss:
        z11_eq = np.stack(
            [np.mean([merged[f"h11_z{ci}_{b}"].to_numpy() for b in backbones], axis=0) for ci in range(11)],
            axis=1,
        )
        y11_m = np.array([
            val_to_idx[str(v).strip().lower()]
            if (pd.notna(v) and str(v).strip().lower() in val_to_idx)
            else -1
            for v in eval_df.set_index("lesion_uid").loc[merged["lesion_uid"], "dx_11class"]
        ], dtype=np.int64)
        t11_eq = _fit_temp_mc(z11_eq[v_mask], y11_m[v_mask])
        p11_eq = softmax(z11_eq / t11_eq, axis=1)
        merged["h11_l_mel_eq"] = z11_eq[:, mel_idx]
        merged["h11_p_mal_eq"] = p11_eq[:, mal11_indices].sum(axis=1)
        merged["h11_t11_eq"] = float(t11_eq)
        # Drop raw per-class per-backbone logits to keep parquet compact
        drop_z = [c for c in merged.columns if c.startswith("h11_z")]
        merged = merged.drop(columns=drop_z)

    merged = merged.drop(columns=["is_val_clean"])
    if limit is None:
        merged.to_parquet(final_pq, index=False)
        print(f"\n[{arm_name} COMPLETE] Saved {final_pq} ({len(merged)} rows, {len(merged.columns)} cols)", flush=True)
    else:
        print(f"[SMOKE {arm_name} PASS] {len(merged)} rows across {backbones}.", flush=True)


def run_medgemma_2x2_matched(
    root: Path,
    pool_parquet: Path,
    adapter_dir: Path,
    out_dir: Path,
    hf_token: Optional[str],
    limit: Optional[int] = None,
) -> None:
    """Same-runtime matched 2x2 MedGemma-4B-IT LoRA check ({256, 448} x {orig_mod, fixed_mod})."""
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = out_dir / "vlm500_medgemma4b_2x2_matched_runtime.parquet"
    if limit is None and out_pq.exists():
        prev = pd.read_parquet(out_pq)
        if len(prev) == 2000:
            print(f"\n[medgemma_2x2 SKIP] Already completed: {out_pq} (2000 rows)", flush=True)
            return

    pool_df = pd.read_parquet(pool_parquet)
    run_df = pool_df.head(limit).copy() if limit is not None else pool_df.copy()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = "google/medgemma-4b-it"

    print(f"\n[medgemma_2x2] Loading {model_id} + frozen LoRA adapter {adapter_dir} in strict native CUDA bfloat16...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id, token=hf_token)
    base_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=hf_token,
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()
    yes_ids, no_ids = _get_disjoint_yes_no_ids(processor.tokenizer)

    conditions = [
        ("lora_256_origmod", 256, True, False),
        ("lora_256_fixedmod", 256, True, True),
        ("lora_448_origmod", 448, False, False),
        ("lora_448_fixedmod", 448, False, True),
    ]

    all_rows: list[dict[str, Any]] = []
    for cond_name, max_side, force_sq, fix_mod in conditions:
        t0 = time.monotonic()
        for idx, r in enumerate(run_df.itertuples(index=False), start=1):
            ip, actual_view = _resolve_primary_image_and_view(r, root)
            mod_str = actual_view if fix_mod else str(getattr(r, "modality", actual_view))
            im = _load_pil(ip, max_side=max_side, force_square=force_sq)
            prompt_txt = _build_p1_prompt(r, mod_str)
            messages = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt_txt}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[im], return_tensors="pt").to(dev)
            with torch.inference_mode():
                out = model(**inputs)
                logits = out.logits[0, -1, :].float()
                log_probs = F.log_softmax(logits, dim=-1)
                lp_yes = float(torch.logsumexp(log_probs[yes_ids], dim=0).item())
                lp_no = float(torch.logsumexp(log_probs[no_ids], dim=0).item())
                diff = lp_yes - lp_no
                p_mal = float(expit(diff))
                mass = float(math.exp(lp_yes) + math.exp(lp_no))
            all_rows.append({
                "condition": cond_name,
                "max_side": int(max_side),
                "force_square": bool(force_sq),
                "fixed_modality": bool(fix_mod),
                "lesion_uid": str(r.lesion_uid),
                "p_mal": p_mal,
                "logit_diff": diff,
                "logp_yes": lp_yes,
                "logp_no": lp_no,
                "mass": mass,
            })
            if idx % 100 == 0 or idx == len(run_df):
                print(f"  [{cond_name}] {idx}/{len(run_df)} ({time.monotonic()-t0:.1f}s)", flush=True)

    res_df = pd.DataFrame(all_rows)
    if limit is None:
        res_df.to_parquet(out_pq, index=False)
        print(f"\n[medgemma_2x2 COMPLETE] Saved {out_pq} ({len(res_df)} rows)", flush=True)
    else:
        print(f"[SMOKE medgemma_2x2 PASS] {len(res_df)} rows across 4 conditions.", flush=True)

    del model, base_model, processor
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, required=True)
    ap.add_argument("--master-parquet", type=Path, required=True)
    ap.add_argument("--pool-parquet", type=Path, required=True)
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--tasks",
        nargs="+",
        default=ALL_ARMS + ["medgemma_2x2"],
        choices=ALL_ARMS + ["medgemma_2x2"],
    )
    ap.add_argument("--backbones", nargs="+", default=ALL_BACKBONES)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--mc-passes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if args.dry_run:
        df = pd.read_parquet(args.master_parquet)
        tr = df[df["split"] == "train"]
        tr_biop = tr[tr["biopsy_proven"].fillna(False).astype(bool)]
        pool = pd.read_parquet(args.pool_parquet)
        assert set(tr["source_dataset"].unique()).issubset(TIER_A_DS)
        assert not (set(tr["source_dataset"].unique()) & TIER_B_DS)
        print(
            f"[DRY-RUN PASS] train={len(tr)} (0 Tier-B), train_biopsy_only={len(tr_biop)}, "
            f"vlm500={len(pool)}, adapter_exists={args.adapter_dir.exists()}"
        )
        return 0

    for t in args.tasks:
        if t == "medgemma_2x2":
            run_medgemma_2x2_matched(
                root=args.project_root,
                pool_parquet=args.pool_parquet,
                adapter_dir=args.adapter_dir,
                out_dir=args.out_dir,
                hf_token=hf_token,
                limit=args.limit,
            )
        else:
            run_encoder_arm(
                arm_name=t,
                root=args.project_root,
                master_parquet=args.master_parquet,
                out_dir=args.out_dir,
                backbones=args.backbones,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lora_r=args.lora_r,
                mc_passes=args.mc_passes,
                seed=args.seed,
                limit=args.limit,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
