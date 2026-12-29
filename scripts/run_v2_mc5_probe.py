#!/usr/bin/env python3
"""Run exact shared MC-5 modality-dropout frozen 11-class probe on frozen v2_*.pt checkpoints.

Directly imports `_extract_backbone_features`, `_run_fusion_cached`, and `_fit_probe_and_predict`
from `scripts.colab_run_final_freeze` so there is ZERO Colab-vs-local implementation drift.
"""
from __future__ import annotations

import gc
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch

from backend.core.schemas import BackboneId
from backend.models.backbone_adapter import BackboneAdapter
from backend.models.dual_stream import DX11_TO_INDEX, DualViewFusionNet, MALIGNANT_11_INDICES
from scripts.colab_run_final_freeze import (
    ALL_BACKBONES,
    _extract_backbone_features,
    _fit_probe_and_predict,
    _run_fusion_cached,
)
from scripts.train_multiview import MasterIndexDataset, encode_active_views

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
WEIGHTS = ROOT / "data" / "weights"
OUT_PQ = PROC / "final_freeze_outputs" / "cotrained_v2_mc5_probe.parquet"


def main() -> int:
    OUT_PQ.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Running exact shared MC-5 probe on frozen v2_*.pt using device={dev}...", flush=True)

    df = pd.read_parquet(PROC / "master_index_clean_eval.parquet")
    eval_df = df[df["split"].isin(["train", "val", "cal", "test"])].copy().reset_index(drop=True)
    val_to_idx = {str(k.value).strip().lower(): int(v) for k, v in DX11_TO_INDEX.items()}
    mel_idx = int(val_to_idx["mel"])
    mal11_indices = list(MALIGNANT_11_INDICES)

    y11_eval = np.array([
        val_to_idx[str(v).strip().lower()]
        if (pd.notna(v) and str(v).strip().lower() in val_to_idx)
        else -1
        for v in eval_df["dx_11class"]
    ], dtype=np.int64)
    tr_probe_mask = (eval_df["split"].to_numpy() == "train") & (y11_eval >= 0)
    tr_df = eval_df.loc[tr_probe_mask].copy().reset_index(drop=True)
    y11_tr_only = y11_eval[tr_probe_mask]
    eval_uids = eval_df["lesion_uid"].astype(str).to_numpy()

    out = pd.DataFrame({
        "lesion_uid": eval_uids,
        "split": eval_df["split"].astype(str).to_numpy(),
        "source_dataset": eval_df["source_dataset"].astype(str).to_numpy(),
        "malignancy_binary": eval_df["malignancy_binary"].to_numpy().astype(int),
    })

    for bb_name in ALL_BACKBONES:
        print(f"\n[v2 MC-5 Probe] Backbone={bb_name}...", flush=True)
        ckpt = torch.load(WEIGHTS / f"v2_{bb_name}.pt", map_location="cpu", weights_only=False)
        backbone = BackboneAdapter(backbone_id=BackboneId(bb_name), pretrained=True, device=dev)
        backbone.load_lora_state_dict(
            ckpt["backbone_lora_state_dict"],
            lora_r=int(ckpt.get("lora_r", 16)),
            lora_alpha=int(ckpt.get("lora_alpha", 32)),
            target_modules=list(ckpt["lora_target_modules"]) if ckpt.get("lora_target_modules") else None,
        )
        backbone.eval()

        fusion = DualViewFusionNet(backbone_dim=int(ckpt["backbone_dim"])).to(dev)
        fusion.load_state_dict(ckpt["fusion_state_dict"], strict=True)
        fusion.eval()

        # Load deterministic eval-mode z_joint from existing predictions_{bb}.parquet (verified identical)
        pred_bb = pd.read_parquet(PROC / f"predictions_{bb_name}.parquet").set_index("lesion_uid").loc[eval_uids]
        z_eval = np.stack(pred_bb["z_joint"].to_numpy(), axis=0).astype(np.float32)

        # 1) eval()-mode frozen probe
        l_mel_ep, p_mel_ep, p_mal11_ep = _fit_probe_and_predict(
            z_eval[tr_probe_mask], y11_tr_only, z_eval, mel_idx, mal11_indices, seed=42
        )

        # 2) Exact shared 5x MC modality-dropout (p=0.35) frozen probe on tr_df
        feats_tr = _extract_backbone_features(
            backbone, tr_df, batch_size=64, nw=0, dev=dev, amp_dtype=None,
            MasterIndexDataset=MasterIndexDataset, encode_active_views=encode_active_views,
        )
        z_mc_list, y_mc_list = [], []
        gen = torch.Generator().manual_seed(42)
        for _ in range(5):
            _, _, z_mc = _run_fusion_cached(
                fusion, feats_tr, dev=dev, apply_mod_drop=True, mod_drop_p=0.35, rng=gen
            )
            z_mc_list.append(z_mc)
            y_mc_list.append(y11_tr_only)
        z_tr_mc = np.concatenate(z_mc_list, axis=0)
        y_tr_mc = np.concatenate(y_mc_list, axis=0)
        l_mel_mc, p_mel_mc, p_mal11_mc = _fit_probe_and_predict(
            z_tr_mc, y_tr_mc, z_eval, mel_idx, mal11_indices, seed=42
        )

        out[f"l_mel_evalprobe_{bb_name}"] = l_mel_ep
        out[f"p_mal11_evalprobe_{bb_name}"] = p_mal11_ep
        out[f"l_mel_mcprobe_{bb_name}"] = l_mel_mc
        out[f"p_mel_mcprobe_{bb_name}"] = p_mel_mc
        out[f"p_mal11_mcprobe_{bb_name}"] = p_mal11_mc
        print(f"  [{bb_name}] Done.", flush=True)

        del backbone, fusion, feats_tr
        gc.collect()
        if dev.type == "mps":
            torch.mps.empty_cache()

    out["l_mel_evalprobe_eq"] = np.mean([out[f"l_mel_evalprobe_{b}"].to_numpy() for b in ALL_BACKBONES], axis=0)
    out["p_mal11_evalprobe_eq"] = np.mean([out[f"p_mal11_evalprobe_{b}"].to_numpy() for b in ALL_BACKBONES], axis=0)
    out["l_mel_mcprobe_eq"] = np.mean([out[f"l_mel_mcprobe_{b}"].to_numpy() for b in ALL_BACKBONES], axis=0)
    out["p_mel_mcprobe_eq"] = np.mean([out[f"p_mel_mcprobe_{b}"].to_numpy() for b in ALL_BACKBONES], axis=0)
    out["p_mal11_mcprobe_eq"] = np.mean([out[f"p_mal11_mcprobe_{b}"].to_numpy() for b in ALL_BACKBONES], axis=0)
    out.to_parquet(OUT_PQ, index=False)
    print(f"\nSaved {OUT_PQ} ({len(out)} rows, {len(out.columns)} cols)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
