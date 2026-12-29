#!/usr/bin/env python3
"""One-shot read-only inference-time Tier-A metadata-masking check (zero retraining).

Runs the 3 frozen co-trained v2_*.pt checkpoints on all 1,099 Tier-A biopsy-proven
in-scope test lesions with:
  (1) original metadata (parity check against predictions_head11_all.parquet), and
  (2) DDI-matched 100% metadata missingness (age=NaN, sex=unknown, site=other_cutaneous,
      domain=NON_ACRAL_CUTANEOUS).

Caches results to data/processed/final_freeze_outputs/tier_a_metadata_masking.parquet
so build_final_freeze_stats.py stays fast and 100% deterministic.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, softmax
from sklearn.metrics import roc_auc_score

from backend.core.schemas import (
    AnatomicalDomain,
    AnatomicalSite,
    BackboneId,
    DX11Class,
    Sex,
)
from backend.models.backbone_adapter import BackboneAdapter
from backend.models.dual_stream import (
    DOMAIN_TO_ID,
    DX11_ORDER,
    DualViewFusionNet,
    MALIGNANT_11_INDICES,
    SEX_TO_ID,
    SITE_TO_ID,
)
from scripts.train_multiview import _build_row_targets, _prep_image_fast

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
WEIGHTS = ROOT / "data" / "weights"
OUT_PARQUET = PROC / "final_freeze_outputs" / "tier_a_metadata_masking.parquet"

TIER_A_DS = ("milk10k", "bald", "derm7pt", "pad_ufes_20")
BACKBONES = (
    ("dermfm_zero", BackboneId.DERMFM_ZERO),
    ("dermlip_panderm", BackboneId.DERMLIP_PANDERM),
    ("dinov2_vitb14", BackboneId.DINOV2_VITB14),
)
MEL_IDX = DX11_ORDER.index(DX11Class.MEL)
MAL_IDXS = list(MALIGNANT_11_INDICES)


def _resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _is_valid_path(val: object) -> bool:
    return val is not None and not (isinstance(val, float) and np.isnan(val)) and bool(str(val).strip())


def main() -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    device = _resolve_device()
    print(f"[Tier-A Metadata Masking] Device: {device}", flush=True)

    h11 = pd.read_parquet(PROC / "predictions_head11_all.parquet")
    mi = pd.read_parquet(PROC / "master_index_clean_eval.parquet")
    in_scope = (h11["biopsy_proven"] == True) & (h11["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    te = h11[(h11["split"] == "test") & (h11["source_dataset"].isin(TIER_A_DS)) & in_scope].copy()
    # Merge image paths and raw metadata columns if not already present
    need_cols = [c for c in ("derm_image_path", "clin_image_path", "age", "sex", "anatomical_site", "anatomical_domain", "modality", "dx_11class", "malignancy_binary") if c not in te.columns]
    if need_cols:
        te = te.merge(mi[["lesion_uid"] + need_cols], on="lesion_uid", how="left")
    te = te.reset_index(drop=True)
    n_te = len(te)
    print(f"[Tier-A Metadata Masking] Loaded {n_te} Tier-A in-scope test lesions.", flush=True)

    # Read locked t11_eq_746 from natcomm_phase1_stats.json
    p1_stats = json.loads((PROC / "natcomm_phase1_stats.json").read_text(encoding="utf-8"))
    t11_746 = float(p1_stats["head11_meta"]["t11_eq_746"])

    # Also read locked per-backbone binary temperatures on n=746 from paper_stats_verified.json (fallback to ckpt T)
    pstats = json.loads((PROC / "paper_stats_verified.json").read_text(encoding="utf-8"))
    t_bin_map = (
        pstats.get("final_freeze", {})
        .get("five_arm_causal_ablation", {})
        .get("arms", {})
        .get("cotrained_v2", {})
        .get("t_by_bk_746", {})
    )

    z11_orig_list, z11_mask_list = [], []
    zbin_orig_list, zbin_mask_list = [], []

    rows_meta = [_build_row_targets(te.iloc[i]) for i in range(n_te)]
    age_orig = torch.stack([m["age_norm"] for m in rows_meta])
    sex_orig = torch.stack([m["sex_id"] for m in rows_meta])
    site_orig = torch.stack([m["site_id"] for m in rows_meta])
    dom_orig = torch.stack([m["domain_id"] for m in rows_meta])

    age_masked = torch.full((n_te,), float("nan"), dtype=torch.float32)
    sex_masked = torch.full((n_te,), SEX_TO_ID[Sex.UNKNOWN], dtype=torch.long)
    site_masked = torch.full((n_te,), SITE_TO_ID[AnatomicalSite.OTHER_CUTANEOUS], dtype=torch.long)
    dom_masked = torch.full((n_te,), DOMAIN_TO_ID[AnatomicalDomain.NON_ACRAL_CUTANEOUS], dtype=torch.long)

    for bk_name, bk_id in BACKBONES:
        print(f"  Encoding {bk_name}...", flush=True)
        ckpt = torch.load(WEIGHTS / f"v2_{bk_name}.pt", map_location="cpu", weights_only=False)
        backbone = BackboneAdapter(bk_id, pretrained=True, image_size=224, device=device).eval()
        backbone.load_lora_state_dict(
            ckpt["backbone_lora_state_dict"],
            lora_r=int(ckpt.get("lora_r", 8)),
            lora_alpha=int(ckpt.get("lora_alpha", 16)),
            target_modules=list(ckpt.get("lora_target_modules", ["qkv", "proj"])),
        )
        backbone.eval()

        fusion = DualViewFusionNet(backbone_dim=backbone.embed_dim).to(device).eval()
        fusion.load_state_dict(ckpt["fusion_state_dict"], strict=True)
        t_bin = float(t_bin_map.get(bk_name, ckpt["temperature"]))

        dim = int(backbone.embed_dim)
        derm_cls = torch.zeros((n_te, dim), dtype=torch.float32)
        clin_cls = torch.zeros((n_te, dim), dtype=torch.float32)
        has_derm = torch.zeros(n_te, dtype=torch.float32)
        has_clin = torch.zeros(n_te, dtype=torch.float32)

        def _encode_slot(col_name: str, out_t: torch.Tensor, flag_t: torch.Tensor) -> None:
            pairs = [(i, str(v)) for i, v in enumerate(te[col_name].tolist()) if _is_valid_path(v)]
            with torch.no_grad():
                for start in range(0, len(pairs), 64):
                    chunk = pairs[start : start + 64]
                    x = torch.stack([_prep_image_fast(p, backbone.preprocess) for _, p in chunk], dim=0).to(device)
                    cls_feat, _ = backbone.encode_image(x)
                    cls_cpu = cls_feat.detach().cpu().float()
                    for local_i, (row_i, _) in enumerate(chunk):
                        out_t[row_i] = cls_cpu[local_i]
                        flag_t[row_i] = 1.0

        _encode_slot("derm_image_path", derm_cls, has_derm)
        _encode_slot("clin_image_path", clin_cls, has_clin)

        l11_o, l11_m = [], []
        lb_o, lb_m = [], []
        with torch.no_grad():
            for start in range(0, n_te, 128):
                end = min(start + 128, n_te)
                dc = derm_cls[start:end].to(device)
                cc = clin_cls[start:end].to(device)
                mm = torch.stack([has_derm[start:end], has_clin[start:end]], dim=1).to(device)

                out_o = fusion(
                    dc, cc, mm,
                    age_orig[start:end].to(device),
                    sex_orig[start:end].to(device),
                    site_orig[start:end].to(device),
                    dom_orig[start:end].to(device),
                )
                out_m = fusion(
                    dc, cc, mm,
                    age_masked[start:end].to(device),
                    sex_masked[start:end].to(device),
                    site_masked[start:end].to(device),
                    dom_masked[start:end].to(device),
                )
                l11_o.append(out_o["logits_11class"].cpu().numpy())
                l11_m.append(out_m["logits_11class"].cpu().numpy())
                lm_o = out_o["logits_mal"].cpu().numpy()
                lm_m = out_m["logits_mal"].cpu().numpy()
                lb_o.append((lm_o[:, 1] - lm_o[:, 0]) / t_bin)
                lb_m.append((lm_m[:, 1] - lm_m[:, 0]) / t_bin)

        z11_orig_list.append(np.concatenate(l11_o, axis=0).astype(np.float64))
        z11_mask_list.append(np.concatenate(l11_m, axis=0).astype(np.float64))
        zbin_orig_list.append(np.concatenate(lb_o, axis=0).astype(np.float64))
        zbin_mask_list.append(np.concatenate(lb_m, axis=0).astype(np.float64))

        del backbone, fusion
        if device.type == "mps":
            torch.mps.empty_cache()

    z11_o_eq = np.mean(z11_orig_list, axis=0)
    z11_m_eq = np.mean(z11_mask_list, axis=0)
    p11_o = softmax(z11_o_eq / t11_746, axis=1)
    p11_m = softmax(z11_m_eq / t11_746, axis=1)

    p_mal11_orig = p11_o[:, MAL_IDXS].sum(axis=1)
    p_mal11_masked = p11_m[:, MAL_IDXS].sum(axis=1)
    l_mel_orig = z11_o_eq[:, MEL_IDX]
    l_mel_masked = z11_m_eq[:, MEL_IDX]
    p_bin_orig = expit(np.mean(zbin_orig_list, axis=0))
    p_bin_masked = expit(np.mean(zbin_mask_list, axis=0))

    max_err = float(np.max(np.abs(p_mal11_orig - te["p_mal11_ak1"].to_numpy(float))))
    print(f"[Parity check] max|p_mal11_orig - predictions_head11_all| = {max_err:.6f}", flush=True)
    if max_err >= 5e-3:
        raise RuntimeError(f"Parity mismatch too large: {max_err:.6f}")

    out_df = te[
        ["lesion_uid", "patient_uid", "source_dataset", "modality", "anatomical_domain", "dx_11class", "malignancy_binary"]
    ].copy()
    out_df["p_mal11_orig"] = p_mal11_orig
    out_df["p_mal11_ddi_masked"] = p_mal11_masked
    out_df["l_mel_orig"] = l_mel_orig
    out_df["l_mel_ddi_masked"] = l_mel_masked
    out_df["p_bin_orig"] = p_bin_orig
    out_df["p_bin_ddi_masked"] = p_bin_masked

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(OUT_PARQUET, index=False)

    y = out_df["malignancy_binary"].to_numpy(int)
    print(
        f"Saved {OUT_PARQUET} ({len(out_df)} rows): "
        f"Head-11 AUROC orig={roc_auc_score(y, p_mal11_orig):.4f} -> DDI-masked={roc_auc_score(y, p_mal11_masked):.4f} "
        f"(delta={roc_auc_score(y, p_mal11_masked) - roc_auc_score(y, p_mal11_orig):+.4f})",
        flush=True,
    )
    for ds in TIER_A_DS:
        sub = out_df[out_df["source_dataset"] == ds]
        ys = sub["malignancy_binary"].to_numpy(int)
        a0 = roc_auc_score(ys, sub["p_mal11_orig"])
        a1 = roc_auc_score(ys, sub["p_mal11_ddi_masked"])
        print(f"  {ds:12s} (n={len(sub):3d}): {a0:.4f} -> {a1:.4f} ({a1 - a0:+.4f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
