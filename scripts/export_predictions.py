from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from backend.core.dependencies import resolve_device
from backend.core.schemas import BackboneId
from backend.models.backbone_adapter import BackboneAdapter
from backend.models.dual_stream import DualViewFusionNet
from scripts.train_multiview import (
    CachedFeatureDataset,
    MasterIndexDataset,
    compute_lora_fingerprint,
    encode_active_views,
    extract_or_load_frozen_features,
)


def export_predictions(
    master_parquet: Path,
    checkpoint_path: Optional[Path],
    backbone_id: BackboneId,
    output_parquet: Path,
    batch_size: int = 32,
    pretrained_backbone: bool = True,
    feature_cache_path: Optional[Path] = None,
    num_workers: Optional[int] = None,
) -> Path:
    """Run batched inference over master_index and export p_mal + z_joint for downstream scripts."""
    device = resolve_device()
    df = pd.read_parquet(master_parquet).copy()
    if df.empty:
        raise ValueError(f"Empty master index at {master_parquet}.")

    backbone = BackboneAdapter(
        backbone_id=backbone_id,
        pretrained=pretrained_backbone,
        image_size=224,
        device=device,
    ).eval()
    fusion = DualViewFusionNet(backbone_dim=backbone.embed_dim).to(device).eval()

    has_lora = False
    lora_fp = "frozen"
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if "fusion_state_dict" in ckpt:
            fusion.load_state_dict(ckpt["fusion_state_dict"], strict=True)
        if "backbone_lora_state_dict" in ckpt and ckpt["backbone_lora_state_dict"]:
            has_lora = True
            lora_fp = compute_lora_fingerprint(ckpt["backbone_lora_state_dict"])
            lora_r = int(ckpt.get("lora_r", 8))
            lora_alpha = int(ckpt.get("lora_alpha", lora_r * 2))
            lora_targets = ckpt.get("lora_target_modules")
            backbone.load_lora_state_dict(
                ckpt["backbone_lora_state_dict"],
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=list(lora_targets) if lora_targets else None,
            )
            backbone.eval()
        if "temperature" in ckpt:
            with torch.no_grad():
                fusion.temperature.fill_(float(ckpt["temperature"]))

    resolved_workers = (4 if device.type == "cuda" else 0) if num_workers is None else int(num_workers)
    pin_mem = device.type == "cuda"
    amp_dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if device.type == "cuda"
        else None
    )

    lora_cache_candidate = Path(f"data/processed/features_lora_{backbone_id.value}.pt")
    use_cached_features = not has_lora
    selected_cache_path = feature_cache_path
    if has_lora:
        req_uids = df["lesion_uid"].astype(str).tolist()
        for cand in (feature_cache_path, lora_cache_candidate):
            if cand is not None and cand.exists():
                meta = torch.load(cand, map_location="cpu", weights_only=False)
                if (
                    meta.get("backbone_id") == backbone_id.value
                    and meta.get("lora_fingerprint", "frozen") == lora_fp
                    and isinstance(meta.get("lesion_uids"), list)
                ):
                    cset = set(str(u) for u in meta["lesion_uids"])
                    if all(u in cset for u in req_uids):
                        use_cached_features = True
                        selected_cache_path = cand
                        break

    if use_cached_features:
        feats = extract_or_load_frozen_features(
            df=df,
            backbone=backbone,
            device=device,
            cache_path=selected_cache_path,
            batch_size=max(batch_size, 64),
            lora_fingerprint=lora_fp,
        )
        loader = DataLoader(
            CachedFeatureDataset(df, feats),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
    else:
        loader = DataLoader(
            MasterIndexDataset(df, backbone.preprocess, is_train=False),
            batch_size=batch_size,
            shuffle=False,
            num_workers=resolved_workers,
            pin_memory=pin_mem,
            persistent_workers=(resolved_workers > 0),
        )

    p_mals: list[float] = []
    z_joints: list[list[float]] = []

    with torch.no_grad():
        for batch in loader:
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
            probs = fusion.calibrated_malignancy_prob(out["logits_mal"]).cpu().numpy()
            z_np = out["z_joint"].cpu().numpy().astype(np.float32)
            p_mals.extend([float(v) for v in probs])
            z_joints.extend([row.tolist() for row in z_np])

    df["p_mal"] = p_mals
    df["z_joint"] = z_joints
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)
    return output_parquet


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export calibrated p_mal and z_joint embeddings from a trained v2 checkpoint."
    )
    parser.add_argument(
        "--master-parquet",
        type=Path,
        default=Path("data/processed/master_index_clean_eval.parquet"),
    )
    parser.add_argument("--backbone", type=BackboneId, default=BackboneId.DERMFM_ZERO)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-parquet", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args(argv)

    master_path = args.master_parquet
    if not master_path.exists():
        master_path = Path("data/processed/master_index.parquet")

    ckpt_path = args.checkpoint or Path(f"data/weights/v2_{args.backbone.value}.pt")
    out_path = args.output_parquet or Path(f"data/processed/predictions_{args.backbone.value}.parquet")
    cache_path = Path(f"data/processed/features_{args.backbone.value}.pt")

    written = export_predictions(
        master_parquet=master_path,
        checkpoint_path=ckpt_path,
        backbone_id=args.backbone,
        output_parquet=out_path,
        batch_size=args.batch_size,
        feature_cache_path=cache_path,
        num_workers=args.num_workers,
    )
    print(f"Exported predictions parquet -> {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
