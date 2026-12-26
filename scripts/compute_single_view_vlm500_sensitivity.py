#!/usr/bin/env python3
"""Read-only single-view (dermoscopy-first) Equal-Logit sensitivity inference on VLM-500 paired encounters (n=139).

Masks out the clinical image on all 139 paired VLM-500 cases so Equal-Logit receives the exact same
single dermoscopic image + matched metadata as all five open-weights VLMs (3B-32B).
Strictly read-only over frozen checkpoints in data/weights/v2_*.pt.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from backend.core.dependencies import resolve_device
from backend.core.schemas import BackboneId
from backend.models.backbone_adapter import BackboneAdapter
from backend.models.dual_stream import DualViewFusionNet
from scripts.train_multiview import MasterIndexDataset, encode_active_views

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
WEIGHTS = ROOT / "data" / "weights"


def main() -> int:
    device = resolve_device()
    print(f"Running read-only single-view Equal-Logit sensitivity on {device}...", flush=True)

    pool = pd.read_parquet(PROCESSED / "vlm500_pool.parquet")
    mi = pd.read_parquet(PROCESSED / "master_index.parquet").set_index("lesion_uid")
    paired_uids = pool.loc[pool["modality"].astype(str).str.lower() == "paired", "lesion_uid"].astype(str).tolist()
    assert len(paired_uids) == 139, f"Expected 139 paired encounters, got {len(paired_uids)}"

    sub_df = mi.loc[paired_uids].reset_index().copy()
    # Mask out clinical image -> strictly single-view dermoscopy-only matching open VLMs!
    sub_df["clin_image_path"] = None

    raw_logits: dict[str, np.ndarray] = {}
    for bk_str, bk_enum in [
        ("dermfm_zero", BackboneId.DERMFM_ZERO),
        ("dermlip_panderm", BackboneId.DERMLIP_PANDERM),
        ("dinov2_vitb14", BackboneId.DINOV2_VITB14),
    ]:
        ckpt_path = WEIGHTS / f"v2_{bk_str}.pt"
        backbone = BackboneAdapter(backbone_id=bk_enum, pretrained=True, image_size=224, device=device).eval()
        fusion = DualViewFusionNet(backbone_dim=backbone.embed_dim).to(device).eval()
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        fusion.load_state_dict(ckpt["fusion_state_dict"], strict=True)
        if ckpt.get("backbone_lora_state_dict"):
            backbone.load_lora_state_dict(
                ckpt["backbone_lora_state_dict"],
                lora_r=int(ckpt.get("lora_r", 16)),
                lora_alpha=int(ckpt.get("lora_alpha", 32)),
                target_modules=list(ckpt["lora_target_modules"]) if ckpt.get("lora_target_modules") else None,
            )
            backbone.eval()

        loader = DataLoader(MasterIndexDataset(sub_df, backbone.preprocess, is_train=False), batch_size=32, shuffle=False, num_workers=0)
        z_list = []
        with torch.no_grad():
            for batch in loader:
                mod_mask = batch["modality_mask"].to(device)
                derm_cls, clin_cls = encode_active_views(
                    backbone=backbone,
                    x_derm=batch["x_derm"].to(device),
                    x_clin=batch["x_clin"].to(device),
                    mod_mask=mod_mask,
                    device=device,
                )
                out = fusion(
                    derm_cls=derm_cls,
                    clin_cls=clin_cls,
                    modality_mask=mod_mask,
                    age_norm=batch["age_norm"].to(device),
                    sex_id=batch["sex_id"].to(device),
                    site_id=batch["site_id"].to(device),
                    domain_id=batch["domain_id"].to(device),
                )
                # Raw binary log-odds z = logit_1 - logit_0 (identical to logit(softmax(logits)[:,1]))
                lm = out["logits_mal"].float()
                z_bin = (lm[:, 1] - lm[:, 0]).cpu().numpy()
                z_list.append(z_bin)
        raw_logits[bk_str] = np.concatenate(z_list)
        print(f"  Done {bk_str}: {len(raw_logits[bk_str])} paired lesions", flush=True)

    stats = json.loads((PROCESSED / "paper_stats_verified.json").read_text(encoding="utf-8"))
    t_eq = float(stats["option_a_v2_stats"]["equal_logit_t_749"])
    z_eq_sv = (raw_logits["dermfm_zero"] + raw_logits["dermlip_panderm"] + raw_logits["dinov2_vitb14"]) / 3.0
    p_eq_sv_paired = expit(z_eq_sv / t_eq)

    # Combine with unchanged single-view predictions on the 361 non-paired VLM-500 cases
    eq_full = pd.read_parquet(PROCESSED / "predictions_equal_logit_m749.parquet").set_index("lesion_uid")
    p_sv_map = dict(zip(paired_uids, p_eq_sv_paired.tolist()))
    out_df = pool[["lesion_uid", "source_dataset", "modality", "fst_stratum", "anatomical_domain", "malignancy_binary", "in_gemini120"]].copy()
    out_df["p_eq_dual"] = [float(eq_full.loc[str(u), "p_mal"]) for u in out_df["lesion_uid"]]
    out_df["p_eq_single_view"] = [float(p_sv_map.get(str(u), eq_full.loc[str(u), "p_mal"])) for u in out_df["lesion_uid"]]
    out_df.to_parquet(PROCESSED / "vlm500_equal_logit_single_view.parquet", index=False)

    print("\n=== Single-View (Dermoscopy-Only) vs Dual-View Equal-Logit on VLM-500 ===")
    for name, mask in [
        ("OVERALL_500", np.ones(len(out_df), bool)),
        ("PAIRED_139", out_df["modality"].astype(str).str.lower().to_numpy() == "paired"),
        ("TIER_B_303", out_df["source_dataset"].isin(["mra_midas", "ddi", "ddi2"]).to_numpy()),
        ("FST_IV_VI_218", (out_df["fst_stratum"] == "FST_IV_VI").to_numpy()),
        ("NESTED_120", out_df["in_gemini120"].to_numpy(bool)),
        ("NESTED_48_PAIRED", out_df["in_gemini120"].to_numpy(bool) & (out_df["modality"].astype(str).str.lower().to_numpy() == "paired")),
    ]:
        y = out_df.loc[mask, "malignancy_binary"].to_numpy(int)
        a_dual = roc_auc_score(y, out_df.loc[mask, "p_eq_dual"])
        a_sv = roc_auc_score(y, out_df.loc[mask, "p_eq_single_view"])
        print(f"  {name:18s}: Dual={a_dual:.4f} | Single-View={a_sv:.4f} (delta={a_sv-a_dual:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
