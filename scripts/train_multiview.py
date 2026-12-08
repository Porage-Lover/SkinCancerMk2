from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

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

    def __init__(self, df: pd.DataFrame, preprocess_fn) -> None:
        self.df = df.reset_index(drop=True)
        self.preprocess_fn = preprocess_fn

    def __len__(self) -> int:
        return len(self.df)

    def _load_tensor(self, path_val: object) -> tuple[torch.Tensor, float]:
        if path_val is None or (isinstance(path_val, float) and np.isnan(path_val)) or not str(path_val).strip():
            return torch.zeros(3, 224, 224, dtype=torch.float32), 0.0
        img = Image.open(Path(str(path_val))).convert("RGB")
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


def extract_or_load_frozen_features(
    df: pd.DataFrame,
    backbone: BackboneAdapter,
    device: torch.device,
    cache_path: Optional[Path] = None,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Encode active image views once under frozen backbone and optionally cache by lesion_uid."""
    req_uids = df["lesion_uid"].astype(str).tolist()
    if cache_path is not None and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            cached.get("backbone_id") == backbone.backbone_id.value
            and isinstance(cached.get("lesion_uids"), list)
        ):
            cached_set = set(str(u) for u in cached["lesion_uids"])
            if all(u in cached_set for u in req_uids):
                logger.info("Reusing cached frozen features from %s", cache_path)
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


def _maybe_apply_lora(backbone: BackboneAdapter, lora_r: int = 8) -> None:
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        target_modules=["qkv", "proj", "out_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    backbone.vision_model = get_peft_model(backbone.vision_model, config)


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
    for param in backbone.parameters():
        param.requires_grad = False
    if enable_lora:
        _maybe_apply_lora(backbone, lora_r=lora_r)

    fusion = DualViewFusionNet(backbone_dim=backbone.embed_dim).to(device)
    qc_mlp = QCArtifactMLP(embed_dim=backbone.embed_dim).to(device)
    concepts = ConceptRouter(embed_dim=backbone.embed_dim).to(device)

    use_cached_features = not enable_lora
    if use_cached_features:
        # Extract & cache full dataframe once so export_predictions can also reuse it cleanly
        features = extract_or_load_frozen_features(
            df=df,
            backbone=backbone,
            device=device,
            cache_path=feature_cache_path,
            batch_size=max(batch_size, 64),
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
            MasterIndexDataset(train_df, backbone.preprocess),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
        )
        val_loader = DataLoader(
            MasterIndexDataset(val_df, backbone.preprocess),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )

    params = (
        list(fusion.parameters())
        + list(qc_mlp.parameters())
        + list(concepts.parameters())
        + [p for p in backbone.parameters() if p.requires_grad]
    )
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)

    for epoch in range(1, epochs + 1):
        fusion.train()
        qc_mlp.train()
        concepts.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            mod_mask = batch["modality_mask"].to(device)
            if use_cached_features:
                derm_cls = batch["derm_cls"].to(device)
                clin_cls = batch["clin_cls"].to(device)
            else:
                x_derm = batch["x_derm"].to(device)
                x_clin = batch["x_clin"].to(device)
                with torch.set_grad_enabled(enable_lora):
                    derm_cls, _ = backbone.encode_image(x_derm)
                    clin_cls, _ = backbone.encode_image(x_clin)

            out = fusion(
                derm_cls=derm_cls,
                clin_cls=clin_cls,
                modality_mask=mod_mask,
                age_norm=batch["age_norm"].to(device),
                sex_id=batch["sex_id"].to(device),
                site_id=batch["site_id"].to(device),
                domain_id=batch["domain_id"].to(device),
            )
            loss_cls = compute_dual_stream_loss(
                out["logits_mal"],
                out["logits_11class"],
                batch["y_mal"].to(device),
                batch["y_11class"].to(device),
            )

            # Primary embedding for QC MLP: prefer derm when present else clin
            has_derm = mod_mask[:, 0:1] > 0.5
            primary_emb = torch.where(has_derm, derm_cls, clin_cls)
            qc_logits = qc_mlp(primary_emb, batch["modality_onehot"].to(device))
            loss_qc = compute_qc_mlp_loss(
                qc_logits,
                batch["monet_target"].to(device),
                batch["monet_mask"].to(device),
                batch["ruler_target"].to(device),
                batch["has_ruler_label"].to(device),
            )

            loss_concept = torch.tensor(0.0, device=device)
            derm_active = mod_mask[:, 0] > 0.5
            if torch.any(derm_active):
                d7_mask = batch["d7_mask"].to(device)[derm_active]
                if torch.any(d7_mask > 0.5):
                    d7_logits = concepts.derm7pt(derm_cls[derm_active])
                    bce_d7 = F.binary_cross_entropy_with_logits(
                        d7_logits, batch["d7_target"].to(device)[derm_active], reduction="none"
                    )
                    loss_concept = loss_concept + (bce_d7 * d7_mask).sum() / d7_mask.sum().clamp_min(1.0)

                br_mask = batch["braaff_mask"].to(device)[derm_active]
                if torch.any(br_mask > 0.5):
                    br_logits = concepts.braaff(derm_cls[derm_active])
                    bce_br = F.binary_cross_entropy_with_logits(
                        br_logits, batch["braaff_target"].to(device)[derm_active], reduction="none"
                    )
                    loss_concept = loss_concept + (bce_br * br_mask).sum() / br_mask.sum().clamp_min(1.0)

            loss = loss_cls + 0.2 * loss_qc + 0.3 * loss_concept
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        logger.info("Epoch %d/%d loss=%.4f", epoch, epochs, total_loss / max(len(train_loader), 1))

    # Post-hoc temperature scaling + 500-bootstrap Platt concept calibration on val
    fusion.eval()
    concepts.eval()
    val_logits, val_labels = [], []
    d7_logits_list, d7_targets_list, d7_masks_list = [], [], []
    br_logits_list, br_targets_list, br_masks_list = [], [], []

    with torch.no_grad():
        for batch in val_loader:
            mod_mask = batch["modality_mask"].to(device)
            if use_cached_features:
                derm_cls = batch["derm_cls"].to(device)
                clin_cls = batch["clin_cls"].to(device)
            else:
                x_derm = batch["x_derm"].to(device)
                x_clin = batch["x_clin"].to(device)
                derm_cls, _ = backbone.encode_image(x_derm)
                clin_cls, _ = backbone.encode_image(x_clin)
            out = fusion(
                derm_cls=derm_cls,
                clin_cls=clin_cls,
                modality_mask=mod_mask,
                age_norm=batch["age_norm"].to(device),
                sex_id=batch["sex_id"].to(device),
                site_id=batch["site_id"].to(device),
                domain_id=batch["domain_id"].to(device),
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
    # Save ONLY custom fusion/QC/concept/LoRA weights (never redistribute CC BY-NC-ND 4.0 base weights)
    payload = {
        "backbone_id": backbone_id.value,
        "backbone_dim": backbone.embed_dim,
        "temperature": t_star,
        "ruler_head_trained": ruler_trained,
        "fusion_state_dict": fusion.state_dict(),
        "qc_mlp_state_dict": qc_mlp.state_dict(),
        "concepts_state_dict": concepts.state_dict(),
    }
    if enable_lora:
        payload["backbone_lora_state_dict"] = {
            k: v.cpu() for k, v in backbone.vision_model.state_dict().items() if "lora_" in k
        }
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
    parser.add_argument("--enable-lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=8)
    args = parser.parse_args(argv)

    ckpt = train_multiview(
        master_parquet=args.master_parquet,
        backbone_id=args.backbone,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        enable_lora=args.enable_lora,
        lora_r=args.lora_r,
        feature_cache_path=Path(f"data/processed/features_{args.backbone.value}.pt"),
    )
    print(f"Saved adapter checkpoint: {ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
