from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from backend.core.schemas import AnatomicalDomain, AnatomicalSite, BackboneId, DX11Class, Modality, Sex
from backend.models.backbone_adapter import BackboneAdapter
from backend.models.concept_head import BRAAFF_SPEC, ConceptRouter, DERM7PT_NAMES
from backend.models.dual_stream import (
    DOMAIN_TO_ID,
    DX11_TO_INDEX,
    DualViewFusionNet,
    SEX_TO_ID,
    SITE_TO_ID,
    compute_dual_stream_loss,
)
from backend.models.qc_artifact_gate import MONET_ARTIFACT_NAMES, QCArtifactMLP, compute_qc_mlp_loss

logger = logging.getLogger(__name__)


def _build_row_targets(row: pd.Series) -> dict[str, object]:
    """Extract metadata and multi-task supervision targets for one row (never includes FST)."""
    age_val = row.get("age")
    age_norm = float((float(age_val) - 50.0) / 25.0) if pd.notna(age_val) else float("nan")
    sex_id = SEX_TO_ID.get(Sex(str(row.get("sex", "unknown"))), 0)
    site_enum = AnatomicalSite(str(row.get("anatomical_site", "other_cutaneous")))
    site_id = SITE_TO_ID.get(site_enum, 0)
    dom_enum = AnatomicalDomain(str(row.get("anatomical_domain", "NON_ACRAL_CUTANEOUS")))
    domain_id = DOMAIN_TO_ID.get(dom_enum, 0)

    dx_raw = row.get("dx_11class")
    y_11 = DX11_TO_INDEX[DX11Class(str(dx_raw))] if pd.notna(dx_raw) and str(dx_raw) else -1
    y_mal = int(row["malignancy_binary"])

    # MONET + ruler QC targets
    monet_target = np.zeros(7, dtype=np.float32)
    monet_mask = np.zeros(7, dtype=np.float32)
    ruler_val = 0.0
    monet_str = row.get("monet_json")
    if pd.notna(monet_str) and str(monet_str).strip():
        parsed = json.loads(str(monet_str))
        for k_idx, k_name in enumerate(MONET_ARTIFACT_NAMES[:7]):
            if k_name in parsed:
                monet_target[k_idx] = float(parsed[k_name])
                monet_mask[k_idx] = 1.0
        if "ruler" in parsed:
            ruler_val = float(parsed["ruler"])

    # Derm7pt targets
    d7_target = np.zeros(len(DERM7PT_NAMES), dtype=np.float32)
    d7_mask = np.zeros(len(DERM7PT_NAMES), dtype=np.float32)
    d7_str = row.get("derm7pt_json")
    if pd.notna(d7_str) and str(d7_str).strip():
        parsed = json.loads(str(d7_str))
        for k_idx, k_name in enumerate(DERM7PT_NAMES):
            if k_name in parsed:
                d7_target[k_idx] = float(parsed[k_name])
                d7_mask[k_idx] = 1.0

    # BRAAFF targets
    braaff_target = np.zeros(len(BRAAFF_SPEC), dtype=np.float32)
    braaff_mask = np.zeros(len(BRAAFF_SPEC), dtype=np.float32)
    braaff_str = row.get("braaff_json")
    if pd.notna(braaff_str) and str(braaff_str).strip():
        parsed = json.loads(str(braaff_str))
        for k_idx, (k_name, _) in enumerate(BRAAFF_SPEC):
            if k_name in parsed:
                braaff_target[k_idx] = float(parsed[k_name])
                braaff_mask[k_idx] = 1.0

    mod_enum = Modality(str(row["modality"]))
    mod_oh = np.array(
        [
            1.0 if mod_enum == Modality.DERMOSCOPIC else 0.0,
            1.0 if mod_enum == Modality.CLINICAL else 0.0,
            1.0 if mod_enum == Modality.PAIRED else 0.0,
        ],
        dtype=np.float32,
    )

    return {
        "modality_onehot": torch.from_numpy(mod_oh),
        "age_norm": torch.tensor(age_norm, dtype=torch.float32),
        "sex_id": torch.tensor(sex_id, dtype=torch.long),
        "site_id": torch.tensor(site_id, dtype=torch.long),
        "domain_id": torch.tensor(domain_id, dtype=torch.long),
        "y_mal": torch.tensor(y_mal, dtype=torch.long),
        "y_11class": torch.tensor(y_11, dtype=torch.long),
        "monet_target": torch.from_numpy(monet_target),
        "monet_mask": torch.from_numpy(monet_mask),
        "ruler_target": torch.tensor(ruler_val, dtype=torch.float32),
        "has_ruler_label": torch.tensor(bool(row.get("has_ruler_label", False)), dtype=torch.bool),
        "d7_target": torch.from_numpy(d7_target),
        "d7_mask": torch.from_numpy(d7_mask),
        "braaff_target": torch.from_numpy(braaff_target),
        "braaff_mask": torch.from_numpy(braaff_mask),
    }


class MasterIndexDataset(Dataset):
    """PyTorch Dataset backed by master_index.parquet (strictly excludes FST from inputs)."""

    def __init__(self, df: pd.DataFrame, preprocess_fn, is_train: bool = False) -> None:
        self.df = df.reset_index(drop=True)
        self.preprocess_fn = preprocess_fn
        self.is_train = bool(is_train)
        self.train_aug = (
            transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomChoice(
                        [
                            transforms.Lambda(lambda img: img),
                            transforms.Lambda(lambda img: img.rotate(90)),
                            transforms.Lambda(lambda img: img.rotate(180)),
                            transforms.Lambda(lambda img: img.rotate(270)),
                            transforms.RandomRotation(degrees=20),
                        ]
                    ),
                    transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.06, hue=0.01),
                ]
            )
            if self.is_train
            else None
        )

    def __len__(self) -> int:
        return len(self.df)

    def _load_tensor(self, path_val: object) -> tuple[torch.Tensor, float]:
        if path_val is None or (isinstance(path_val, float) and np.isnan(path_val)) or not str(path_val).strip():
            return torch.zeros(3, 224, 224, dtype=torch.float32), 0.0
        with Image.open(Path(str(path_val))) as im:
            img = im.convert("RGB")
        if self.train_aug is not None:
            img = self.train_aug(img)
        return self.preprocess_fn(img), 1.0

    def __getitem__(self, idx: int) -> dict[str, object]:
        row = self.df.iloc[idx]
        x_derm, has_derm = self._load_tensor(row.get("derm_image_path"))
        x_clin, has_clin = self._load_tensor(row.get("clin_image_path"))
        item = _build_row_targets(row)
        item["x_derm"] = x_derm
        item["x_clin"] = x_clin
        item["modality_mask"] = torch.tensor([has_derm, has_clin], dtype=torch.float32)
        return item


class CachedFeatureDataset(Dataset):
    """Lightweight dataset pairing tabular metadata/targets with pre-extracted frozen CLS features."""

    def __init__(self, df: pd.DataFrame, features: dict[str, Any]) -> None:
        self.df = df.reset_index(drop=True)
        uid_map = {str(u): idx for idx, u in enumerate(features["lesion_uids"])}
        indices = [uid_map[str(u)] for u in self.df["lesion_uid"].astype(str)]
        idx_t = torch.tensor(indices, dtype=torch.long)
        self.derm_cls = features["derm_cls"][idx_t]
        self.clin_cls = features["clin_cls"][idx_t]
        self.has_derm = features["has_derm"][idx_t]
        self.has_clin = features["has_clin"][idx_t]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, object]:
        item = _build_row_targets(self.df.iloc[idx])
        item["derm_cls"] = self.derm_cls[idx]
        item["clin_cls"] = self.clin_cls[idx]
        item["modality_mask"] = torch.tensor(
            [float(self.has_derm[idx].item()), float(self.has_clin[idx].item())],
            dtype=torch.float32,
        )
        return item


def _prep_image_fast(path_str: str, preprocess_fn) -> torch.Tensor:
    with Image.open(Path(path_str)) as im:
        try:
            im.draft("RGB", (512, 512))
        except Exception:
            pass
        rgb = im.convert("RGB")
        if max(rgb.size) > 512:
            rgb = rgb.resize((512, 512), resample=Image.Resampling.BILINEAR)
        return preprocess_fn(rgb)


def compute_lora_fingerprint(lora_sd: Optional[dict[str, torch.Tensor]]) -> str:
    """Compute a deterministic fingerprint for a LoRA state dict (or 'frozen')."""
    if not lora_sd:
        return "frozen"
    h = hashlib.sha256()
    for key in sorted(lora_sd):
        h.update(key.encode("utf-8"))
        tensor = lora_sd[key].detach().cpu().contiguous()
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()[:16]


def extract_or_load_frozen_features(
    df: pd.DataFrame,
    backbone: BackboneAdapter,
    device: torch.device,
    cache_path: Optional[Path] = None,
    batch_size: int = 64,
    lora_fingerprint: str = "frozen",
) -> dict[str, Any]:
    """Encode active image views once under frozen backbone and optionally cache by lesion_uid."""
    req_uids = df["lesion_uid"].astype(str).tolist()
    if cache_path is not None and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            cached.get("backbone_id") == backbone.backbone_id.value
            and cached.get("lora_fingerprint", "frozen") == lora_fingerprint
            and isinstance(cached.get("lesion_uids"), list)
        ):
            cached_set = set(str(u) for u in cached["lesion_uids"])
            if all(u in cached_set for u in req_uids):
                logger.info("Reusing cached features (%s) from %s", lora_fingerprint, cache_path)
                return cached

    n = len(df)
    dim = int(backbone.embed_dim)
    derm_cls_all = torch.zeros((n, dim), dtype=torch.float32)
    clin_cls_all = torch.zeros((n, dim), dtype=torch.float32)
    has_derm_all = torch.zeros(n, dtype=torch.float32)
    has_clin_all = torch.zeros(n, dtype=torch.float32)

    def _is_valid_path(val: object) -> bool:
        return val is not None and not (isinstance(val, float) and np.isnan(val)) and bool(str(val).strip())

    def _encode_slot(col_name: str, out_tensor: torch.Tensor, flag_tensor: torch.Tensor) -> None:
        pairs = [
            (row_idx, str(val))
            for row_idx, val in enumerate(df[col_name].tolist())
            if _is_valid_path(val)
        ]
        if not pairs:
            return
        backbone.eval()
        with ThreadPoolExecutor(max_workers=8) as pool, torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                chunk = pairs[start : start + batch_size]
                tensors = list(pool.map(lambda item: _prep_image_fast(item[1], backbone.preprocess), chunk))
                x = torch.stack(tensors, dim=0).to(device)
                cls_feat, _ = backbone.encode_image(x)
                cls_cpu = cls_feat.detach().cpu().float()
                for local_i, (row_idx, _) in enumerate(chunk):
                    out_tensor[row_idx] = cls_cpu[local_i]
                    flag_tensor[row_idx] = 1.0

    _encode_slot("derm_image_path", derm_cls_all, has_derm_all)
    _encode_slot("clin_image_path", clin_cls_all, has_clin_all)

    payload: dict[str, Any] = {
        "backbone_id": backbone.backbone_id.value,
        "lora_fingerprint": lora_fingerprint,
        "lesion_uids": req_uids,
        "derm_cls": derm_cls_all,
        "clin_cls": clin_cls_all,
        "has_derm": has_derm_all,
        "has_clin": has_clin_all,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, cache_path)
    return payload


def encode_active_views(
    backbone: BackboneAdapter,
    x_derm: torch.Tensor,
    x_clin: torch.Tensor,
    mod_mask: torch.Tensor,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode only present dermoscopy/clinical slots under optional CUDA autocast, returning FP32 CLS tensors."""
    batch_size = int(mod_mask.shape[0])
    dim = int(backbone.embed_dim)
    derm_cls = torch.zeros((batch_size, dim), device=device, dtype=torch.float32)
    clin_cls = torch.zeros((batch_size, dim), device=device, dtype=torch.float32)
    amp_enabled = device.type == "cuda" and amp_dtype is not None

    derm_idx = torch.nonzero(mod_mask[:, 0] > 0.5, as_tuple=False).squeeze(-1)
    if derm_idx.numel() > 0:
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            c_d, _ = backbone.encode_image(x_derm.index_select(0, derm_idx))
        derm_cls = derm_cls.index_copy(0, derm_idx, c_d.float())

    clin_idx = torch.nonzero(mod_mask[:, 1] > 0.5, as_tuple=False).squeeze(-1)
    if clin_idx.numel() > 0:
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            c_c, _ = backbone.encode_image(x_clin.index_select(0, clin_idx))
        clin_cls = clin_cls.index_copy(0, clin_idx, c_c.float())

    return derm_cls, clin_cls


def _compute_batch_loss(
    batch: dict[str, Any],
    derm_cls: torch.Tensor,
    clin_cls: torch.Tensor,
    mod_mask: torch.Tensor,
    fusion: DualViewFusionNet,
    qc_mlp: QCArtifactMLP,
    concepts: ConceptRouter,
    device: torch.device,
    non_blocking: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    out = fusion(
        derm_cls=derm_cls,
        clin_cls=clin_cls,
        modality_mask=mod_mask,
        age_norm=batch["age_norm"].to(device, non_blocking=non_blocking),
        sex_id=batch["sex_id"].to(device, non_blocking=non_blocking),
        site_id=batch["site_id"].to(device, non_blocking=non_blocking),
        domain_id=batch["domain_id"].to(device, non_blocking=non_blocking),
    )
    loss_cls = compute_dual_stream_loss(
        out["logits_mal"],
        out["logits_11class"],
        batch["y_mal"].to(device, non_blocking=non_blocking),
        batch["y_11class"].to(device, non_blocking=non_blocking),
    )

    has_derm = mod_mask[:, 0:1] > 0.5
    primary_emb = torch.where(has_derm, derm_cls, clin_cls)
    qc_logits = qc_mlp(primary_emb, batch["modality_onehot"].to(device, non_blocking=non_blocking))
    loss_qc = compute_qc_mlp_loss(
        qc_logits,
        batch["monet_target"].to(device, non_blocking=non_blocking),
        batch["monet_mask"].to(device, non_blocking=non_blocking),
        batch["ruler_target"].to(device, non_blocking=non_blocking),
        batch["has_ruler_label"].to(device, non_blocking=non_blocking),
    )

    loss_concept = torch.tensor(0.0, device=device)
    derm_active = mod_mask[:, 0] > 0.5
    if torch.any(derm_active):
        d7_mask = batch["d7_mask"].to(device, non_blocking=non_blocking)[derm_active]
        if torch.any(d7_mask > 0.5):
            d7_logits = concepts.derm7pt(derm_cls[derm_active])
            bce_d7 = F.binary_cross_entropy_with_logits(
                d7_logits,
                batch["d7_target"].to(device, non_blocking=non_blocking)[derm_active],
                reduction="none",
            )
            loss_concept = loss_concept + (bce_d7 * d7_mask).sum() / d7_mask.sum().clamp_min(1.0)

        br_mask = batch["braaff_mask"].to(device, non_blocking=non_blocking)[derm_active]
        if torch.any(br_mask > 0.5):
            br_logits = concepts.braaff(derm_cls[derm_active])
            bce_br = F.binary_cross_entropy_with_logits(
                br_logits,
                batch["braaff_target"].to(device, non_blocking=non_blocking)[derm_active],
                reduction="none",
            )
            loss_concept = loss_concept + (bce_br * br_mask).sum() / br_mask.sum().clamp_min(1.0)

    total = loss_cls + 0.2 * loss_qc + 0.3 * loss_concept
    return total, out


def _clone_cpu_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def train_multiview(
    master_parquet: Path,
    backbone_id: BackboneId,
    output_dir: Path,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 3e-4,
    enable_lora: bool = False,
    lora_r: int = 8,
    pretrained_backbone: bool = True,
    feature_cache_path: Optional[Path] = None,
    lora_lr: float = 1e-4,
    num_workers: Optional[int] = None,
    grad_accum_steps: int = 1,
    init_lora_from: Optional[Path] = None,
) -> Path:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    df = pd.read_parquet(master_parquet)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    if train_df.empty or val_df.empty:
        raise ValueError("master_index.parquet must contain non-empty 'train' and 'val' splits.")

    backbone = BackboneAdapter(backbone_id=backbone_id, pretrained=pretrained_backbone, device=device)
    init_ckpt: Optional[dict[str, Any]] = None
    preserved_lora_sd: Optional[dict[str, torch.Tensor]] = None
    lora_fp = "frozen"
    if init_lora_from is not None and init_lora_from.exists() and not enable_lora:
        init_ckpt = torch.load(init_lora_from, map_location=device, weights_only=False)
        if init_ckpt.get("backbone_lora_state_dict"):
            preserved_lora_sd = {
                k: v.detach().cpu().clone()
                for k, v in init_ckpt["backbone_lora_state_dict"].items()
            }
            backbone.load_lora_state_dict(
                init_ckpt["backbone_lora_state_dict"],
                lora_r=int(init_ckpt.get("lora_r", lora_r)),
                lora_alpha=int(init_ckpt.get("lora_alpha", int(init_ckpt.get("lora_r", lora_r)) * 2)),
                target_modules=list(init_ckpt["lora_target_modules"])
                if init_ckpt.get("lora_target_modules")
                else None,
            )
            lora_fp = compute_lora_fingerprint(preserved_lora_sd)
            backbone.eval()

    for param in backbone.parameters():
        param.requires_grad = False
    if enable_lora:
        backbone.apply_lora(lora_r=lora_r)

    fusion = DualViewFusionNet(backbone_dim=backbone.embed_dim).to(device)
    qc_mlp = QCArtifactMLP(embed_dim=backbone.embed_dim).to(device)
    concepts = ConceptRouter(embed_dim=backbone.embed_dim).to(device)
    if init_ckpt is not None:
        if "fusion_state_dict" in init_ckpt:
            fusion.load_state_dict(init_ckpt["fusion_state_dict"], strict=True)
        if "qc_mlp_state_dict" in init_ckpt:
            qc_mlp.load_state_dict(init_ckpt["qc_mlp_state_dict"], strict=True)
        if "concepts_state_dict" in init_ckpt:
            concepts.load_state_dict(init_ckpt["concepts_state_dict"], strict=True)

    resolved_workers = (4 if device.type == "cuda" else 0) if num_workers is None else int(num_workers)
    pin_mem = device.type == "cuda"
    amp_dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if (device.type == "cuda" and enable_lora)
        else None
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    use_cached_features = not enable_lora
    if use_cached_features:
        # Extract & cache full dataframe once so export_predictions can also reuse it cleanly
        features = extract_or_load_frozen_features(
            df=df,
            backbone=backbone,
            device=device,
            cache_path=feature_cache_path,
            batch_size=max(batch_size, 64),
            lora_fingerprint=lora_fp,
        )
        train_loader = DataLoader(
            CachedFeatureDataset(train_df, features),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
        )
        val_loader = DataLoader(
            CachedFeatureDataset(val_df, features),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
    else:
        train_loader = DataLoader(
            MasterIndexDataset(train_df, backbone.preprocess, is_train=True),
            batch_size=batch_size,
            shuffle=True,
            num_workers=resolved_workers,
            pin_memory=pin_mem,
            persistent_workers=(resolved_workers > 0),
        )
        val_loader = DataLoader(
            MasterIndexDataset(val_df, backbone.preprocess, is_train=False),
            batch_size=batch_size,
            shuffle=False,
            num_workers=resolved_workers,
            pin_memory=pin_mem,
            persistent_workers=(resolved_workers > 0),
        )

    head_params = list(fusion.parameters()) + list(qc_mlp.parameters()) + list(concepts.parameters())
    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    param_groups: list[dict[str, Any]] = [{"params": head_params, "lr": lr}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": lora_lr})
    all_trainable_params = head_params + lora_params
    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=1e-2)

    grad_accum = max(1, int(grad_accum_steps))
    num_batches = max(len(train_loader), 1)
    opt_steps_per_epoch = max(math.ceil(num_batches / grad_accum), 1)
    total_steps = max(epochs * opt_steps_per_epoch, 1)
    warmup_steps = min(opt_steps_per_epoch, total_steps)

    def _lr_lambda(step_idx: int) -> float:
        if warmup_steps > 1 and step_idx < warmup_steps:
            return 0.1 + 0.9 * (float(step_idx + 1) / float(warmup_steps))
        denom = max(total_steps - warmup_steps, 1)
        progress = min(max(float(step_idx - warmup_steps) / float(denom), 0.0), 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_score = -float("inf")
    best_snapshot: Optional[dict[str, Any]] = None

    for epoch in range(1, epochs + 1):
        fusion.train()
        qc_mlp.train()
        concepts.train()
        if enable_lora:
            backbone.train()
        else:
            backbone.eval()

        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step_i, batch in enumerate(train_loader, start=1):
            mod_mask = batch["modality_mask"].to(device, non_blocking=pin_mem)
            if use_cached_features:
                derm_cls = batch["derm_cls"].to(device, non_blocking=pin_mem)
                clin_cls = batch["clin_cls"].to(device, non_blocking=pin_mem)
            else:
                x_derm = batch["x_derm"].to(device, non_blocking=pin_mem)
                x_clin = batch["x_clin"].to(device, non_blocking=pin_mem)
                derm_cls, clin_cls = encode_active_views(
                    backbone=backbone,
                    x_derm=x_derm,
                    x_clin=x_clin,
                    mod_mask=mod_mask,
                    device=device,
                    amp_dtype=amp_dtype,
                )

            loss, _ = _compute_batch_loss(
                batch=batch,
                derm_cls=derm_cls,
                clin_cls=clin_cls,
                mod_mask=mod_mask,
                fusion=fusion,
                qc_mlp=qc_mlp,
                concepts=concepts,
                device=device,
                non_blocking=pin_mem,
            )
            scaled_loss = loss / float(grad_accum)
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            total_loss += float(loss.item())

            if (step_i % grad_accum == 0) or (step_i == num_batches):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(all_trainable_params, max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(all_trainable_params, max_norm=1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        # Validation pass for best-checkpoint selection
        fusion.eval()
        qc_mlp.eval()
        concepts.eval()
        backbone.eval()
        epoch_val_logits, epoch_val_labels = [], []
        val_loss_sum = 0.0
        with torch.no_grad():
            for batch in val_loader:
                mod_mask = batch["modality_mask"].to(device, non_blocking=pin_mem)
                if use_cached_features:
                    derm_cls = batch["derm_cls"].to(device, non_blocking=pin_mem)
                    clin_cls = batch["clin_cls"].to(device, non_blocking=pin_mem)
                else:
                    x_derm = batch["x_derm"].to(device, non_blocking=pin_mem)
                    x_clin = batch["x_clin"].to(device, non_blocking=pin_mem)
                    derm_cls, clin_cls = encode_active_views(
                        backbone=backbone,
                        x_derm=x_derm,
                        x_clin=x_clin,
                        mod_mask=mod_mask,
                        device=device,
                        amp_dtype=amp_dtype,
                    )
                v_loss, v_out = _compute_batch_loss(
                    batch=batch,
                    derm_cls=derm_cls,
                    clin_cls=clin_cls,
                    mod_mask=mod_mask,
                    fusion=fusion,
                    qc_mlp=qc_mlp,
                    concepts=concepts,
                    device=device,
                    non_blocking=pin_mem,
                )
                val_loss_sum += float(v_loss.item())
                epoch_val_logits.append(v_out["logits_mal"].cpu())
                epoch_val_labels.append(batch["y_mal"].cpu())

        cat_val_logits = torch.cat(epoch_val_logits, dim=0)
        cat_val_labels = torch.cat(epoch_val_labels, dim=0).numpy()
        val_probs = torch.softmax(cat_val_logits, dim=-1)[:, 1].numpy()
        if len(np.unique(cat_val_labels)) >= 2:
            val_metric = float(roc_auc_score(cat_val_labels, val_probs))
            score = val_metric
        else:
            val_metric = float("nan")
            score = -val_loss_sum / max(len(val_loader), 1)

        avg_train_loss = total_loss / num_batches
        msg = f"Epoch {epoch}/{epochs} train_loss={avg_train_loss:.4f} val_auroc={val_metric:.4f}"
        print(msg, flush=True)
        logger.info(msg)

        if score >= best_score:
            best_score = score
            best_snapshot = {
                "fusion": _clone_cpu_state(fusion),
                "qc_mlp": _clone_cpu_state(qc_mlp),
                "concepts": _clone_cpu_state(concepts),
                "lora": backbone.extract_lora_state_dict() if enable_lora else {},
            }

    if best_snapshot is not None:
        fusion.load_state_dict(best_snapshot["fusion"], strict=True)
        qc_mlp.load_state_dict(best_snapshot["qc_mlp"], strict=True)
        concepts.load_state_dict(best_snapshot["concepts"], strict=True)
        if enable_lora and best_snapshot["lora"]:
            backbone.vision_model.load_state_dict(best_snapshot["lora"], strict=False)

    # Post-hoc temperature scaling + 500-bootstrap Platt concept calibration on val
    fusion.eval()
    concepts.eval()
    backbone.eval()
    val_logits, val_labels = [], []
    d7_logits_list, d7_targets_list, d7_masks_list = [], [], []
    br_logits_list, br_targets_list, br_masks_list = [], [], []

    with torch.no_grad():
        for batch in val_loader:
            mod_mask = batch["modality_mask"].to(device, non_blocking=pin_mem)
            if use_cached_features:
                derm_cls = batch["derm_cls"].to(device, non_blocking=pin_mem)
                clin_cls = batch["clin_cls"].to(device, non_blocking=pin_mem)
            else:
                x_derm = batch["x_derm"].to(device, non_blocking=pin_mem)
                x_clin = batch["x_clin"].to(device, non_blocking=pin_mem)
                derm_cls, clin_cls = encode_active_views(
                    backbone=backbone,
                    x_derm=x_derm,
                    x_clin=x_clin,
                    mod_mask=mod_mask,
                    device=device,
                    amp_dtype=amp_dtype,
                )
            out = fusion(
                derm_cls=derm_cls,
                clin_cls=clin_cls,
                modality_mask=mod_mask,
                age_norm=batch["age_norm"].to(device, non_blocking=pin_mem),
                sex_id=batch["sex_id"].to(device, non_blocking=pin_mem),
                site_id=batch["site_id"].to(device, non_blocking=pin_mem),
                domain_id=batch["domain_id"].to(device, non_blocking=pin_mem),
            )
            val_logits.append(out["logits_mal"].cpu())
            val_labels.append(batch["y_mal"].cpu())

            derm_active = mod_mask[:, 0] > 0.5
            if torch.any(derm_active):
                d7_logits_list.append(concepts.derm7pt(derm_cls[derm_active]).cpu().numpy())
                d7_targets_list.append(batch["d7_target"][derm_active.cpu()].numpy())
                d7_masks_list.append(batch["d7_mask"][derm_active.cpu()].numpy())
                br_logits_list.append(concepts.braaff(derm_cls[derm_active]).cpu().numpy())
                br_targets_list.append(batch["braaff_target"][derm_active.cpu()].numpy())
                br_masks_list.append(batch["braaff_mask"][derm_active.cpu()].numpy())

    t_star = fusion.fit_temperature(torch.cat(val_logits, dim=0), torch.cat(val_labels, dim=0))
    if d7_logits_list:
        concepts.derm7pt.calibrator.fit_oof_platt(
            np.concatenate(d7_logits_list, axis=0),
            np.concatenate(d7_targets_list, axis=0),
            mask=np.concatenate(d7_masks_list, axis=0),
        )
    if br_logits_list:
        concepts.braaff.calibrator.fit_oof_platt(
            np.concatenate(br_logits_list, axis=0),
            np.concatenate(br_targets_list, axis=0),
            mask=np.concatenate(br_masks_list, axis=0),
        )

    ruler_trained = bool(train_df["has_ruler_label"].any())
    with torch.no_grad():
        qc_mlp.ruler_head_trained.fill_(ruler_trained)

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"v2_{backbone_id.value}.pt"
    has_saved_lora = bool(enable_lora or preserved_lora_sd)
    # Save ONLY custom fusion/QC/concept/LoRA weights (never redistribute CC BY-NC-ND 4.0 base weights)
    payload: dict[str, Any] = {
        "backbone_id": backbone_id.value,
        "backbone_dim": backbone.embed_dim,
        "temperature": t_star,
        "ruler_head_trained": ruler_trained,
        "lora_enabled": has_saved_lora,
        "lora_r": int(backbone.lora_r),
        "lora_alpha": int(backbone.lora_alpha),
        "lora_target_modules": list(backbone.lora_target_modules),
        "fusion_state_dict": fusion.state_dict(),
        "qc_mlp_state_dict": qc_mlp.state_dict(),
        "concepts_state_dict": concepts.state_dict(),
    }
    if enable_lora:
        payload["backbone_lora_state_dict"] = backbone.extract_lora_state_dict()
    elif preserved_lora_sd:
        payload["backbone_lora_state_dict"] = preserved_lora_sd
    torch.save(payload, ckpt_path)
    return ckpt_path


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train DualViewFusionNet + QC + ConceptHeads on Colab Pro / MPS.")
    parser.add_argument("--master-parquet", type=Path, default=Path("data/processed/master_index.parquet"))
    parser.add_argument("--backbone", type=BackboneId, default=BackboneId.DERMFM_ZERO)
    parser.add_argument("--output-dir", type=Path, default=Path("data/weights"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--enable-lora", "--lora-unfreeze", dest="enable_lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--init-lora-from", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    args = parser.parse_args(argv)

    default_cache = (
        Path(f"data/processed/features_lora_{args.backbone.value}.pt")
        if (args.init_lora_from is not None and not args.enable_lora)
        else Path(f"data/processed/features_{args.backbone.value}.pt")
    )

    ckpt = train_multiview(
        master_parquet=args.master_parquet,
        backbone_id=args.backbone,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        enable_lora=args.enable_lora,
        lora_r=args.lora_r,
        feature_cache_path=default_cache,
        lora_lr=args.lora_lr,
        num_workers=args.num_workers,
        grad_accum_steps=args.grad_accum_steps,
        init_lora_from=args.init_lora_from,
    )
    print(f"Saved adapter checkpoint: {ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
