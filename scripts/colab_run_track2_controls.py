from __future__ import annotations

import argparse
import json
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

# ==============================================================================
# Nature Communications Track 2 GPU Controls (Strict 0% External Tier-B Leakage!)
#
# Control 2A (--task binary_ablation):
#   Train exact-matched Rank-16 LoRA DualViewFusionNet encoders across all 3
#   backbones (DermFM-Zero, DermLIP-PanDerm, DINOv2) under PURE BINARY BCE LOSS
#   ONLY (lambda_11 = 0.0, lambda_consistency = 0.0, lambda_qc = 0.0,
#   lambda_concept = 0.0). Then extract frozen 512-D z_joint embeddings and fit
#   a post-hoc 11-class linear probe strictly on Tier-A train rows (0 encoder
#   updates, 0 Tier-B rows) to test whether binary-head melanoma subspace
#   collapse occurs WITHOUT multi-task 11-class supervision.
#
# Control 2B (--task res_parity):
#   Evaluate frozen MedGemma-4B-IT (Zero-Shot & saved Tier-A LoRA adapter) on
#   VLM-500 in strict native CUDA bfloat16 at:
#     (1) zs_mg4_256           (256x256, matching colab_dataset_256.tar training)
#     (2) zs_mg4_448           (448px, matching LoRA eval cap)
#     (3) zs_mg4_768_fixedmod  (768px, view-accurate modality text on Paired-139)
#     (4) lora_mg4_256         (256x256, zero train-to-test resolution shift)
#     (5) lora_mg4_448_fixedmod(448px, view-accurate modality text on Paired-139)
# ==============================================================================

TIER_A_DS = {"milk10k", "bald", "derm7pt", "pad_ufes_20"}
TIER_B_DS = {"mra_midas", "ddi", "ddi2"}

P1_PROMPT = (
    "You are a board-certified dermatologist. Patient age={age}, sex={sex}, "
    "anatomical_site={anatomical_site}, modality={modality}. "
    "Based on the visual morphology and patient context, is this skin lesion "
    "histopathologically malignant (skin cancer, including melanoma, basal cell carcinoma, "
    "squamous cell carcinoma, or actinic keratosis/intraepidermal carcinoma) rather than benign? "
    "Answer with strictly one word: Yes or No."
)


def _resolve_img_vlm(row: Any, data_root: Path) -> tuple[Optional[Path], str]:
    """Return (resolved_path, actual_single_view_modality_label)."""
    for col, view_mod in (("derm_image_path", "dermoscopic"), ("clin_image_path", "clinical")):
        val = getattr(row, col, None)
        if val is not None and not (isinstance(val, float) and np.isnan(val)) and str(val).strip():
            s = str(val).strip()
            p = Path(s)
            for cand in (
                p,
                data_root / s,
                data_root / "vlm500_imgs" / p.name,
                Path("/content/vlm500_imgs") / p.name,
                data_root / "data" / "raw" / p.name,
            ):
                if cand.exists():
                    return cand, view_mod
    return None, str(getattr(row, "modality", "unknown"))


def _extract_yes_no_6var(logits_1d: torch.Tensor, tokenizer: Any) -> tuple[float, float, float, float]:
    log_probs = torch.log_softmax(logits_1d.float(), dim=-1).cpu().numpy()
    yes_ids: set[int] = set()
    no_ids: set[int] = set()
    for v in ("Yes", "yes", "YES", " Yes", " yes", " YES"):
        toks = tokenizer.encode(v, add_special_tokens=False)
        if toks:
            yes_ids.add(int(toks[0]))
    for v in ("No", "no", "NO", " No", " no", " NO"):
        toks = tokenizer.encode(v, add_special_tokens=False)
        if toks:
            no_ids.add(int(toks[0]))
    overlap = yes_ids & no_ids
    yes_ids -= overlap
    no_ids -= overlap
    lp_yes = float(logsumexp(log_probs[sorted(yes_ids)])) if yes_ids else -20.0
    lp_no = float(logsumexp(log_probs[sorted(no_ids)])) if no_ids else -20.0
    mass = float(np.exp(lp_yes) + np.exp(lp_no))
    return float(expit(lp_yes - lp_no)), lp_yes, lp_no, mass


def _fit_temp_1d(logits: np.ndarray, y: np.ndarray) -> float:
    def _nll(t: float) -> float:
        p = np.clip(expit(logits / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def run_res_parity(
    root: Path,
    pool_df: pd.DataFrame,
    out_dir: Path,
    adapter_dir: Path,
    model_id: str = "google/medgemma-4b-it",
    limit: Optional[int] = None,
) -> None:
    """Control 2B: Resolution (256/448/768) & single-view modality-text parity for MedGemma-4B."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8:
        raise RuntimeError("Ampere+ CUDA GPU required for strict native bfloat16 MedGemma-4B parity.")

    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    hf_token = os.environ.get("HF_TOKEN")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_df = pool_df.head(limit).copy() if limit is not None else pool_df.copy()

    def _run_cond(model: Any, processor: Any, cond_name: str, max_side: int, force_exact_square: bool, fix_mod: bool) -> pd.DataFrame:
        ckpt_p = out_dir / f"_ckpt_res_{cond_name}.parquet"
        if limit is None and ckpt_p.exists():
            prev = pd.read_parquet(ckpt_p)
            if len(prev) == len(run_df):
                print(f"  [SKIP] Reusing completed checkpoint {ckpt_p} ({len(prev)} rows)", flush=True)
                return prev
        model.eval()
        tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        dev = next(model.parameters()).device
        rows: list[dict[str, Any]] = []
        t0 = time.monotonic()
        with torch.inference_mode():
            for i, r in enumerate(run_df.itertuples(index=False), start=1):
                ip, view_mod = _resolve_img_vlm(r, root)
                if ip is None:
                    raise FileNotFoundError(f"Missing VLM-500 image for {r.lesion_uid}")
                with Image.open(ip) as im:
                    rgb = im.convert("RGB")
                    if force_exact_square:
                        # Exact match to colab_dataset_256.tar (resize to max_side x max_side)
                        rgb = rgb.resize((max_side, max_side), resample=Image.Resampling.BICUBIC)
                    elif max(rgb.size) > max_side:
                        rgb.thumbnail((max_side, max_side), resample=Image.Resampling.BICUBIC)
                age_s = str(int(r.age)) if pd.notna(r.age) else "unknown"
                sex_s = str(r.sex) if pd.notna(r.sex) else "unknown"
                site_s = str(r.anatomical_site)
                mod_s = view_mod if fix_mod else str(r.modality)
                txt = P1_PROMPT.format(age=age_s, sex=sex_s, anatomical_site=site_s, modality=mod_s)
                msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": txt}]}]
                prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = processor(text=prompt, images=[rgb], return_tensors="pt").to(dev)
                try:
                    out = model(**inp, use_cache=False, logits_to_keep=1)
                except TypeError:
                    out = model(**inp, use_cache=False)
                p, lp_y, lp_n, mass = _extract_yes_no_6var(out.logits[0, -1, :], tok)
                rows.append({
                    "condition": cond_name,
                    "max_side": int(max_side),
                    "force_square": bool(force_exact_square),
                    "fixed_modality": bool(fix_mod),
                    "lesion_uid": str(r.lesion_uid),
                    "p_mal": float(p),
                    "logit_diff": float(lp_y - lp_n),
                    "logp_yes": float(lp_y),
                    "logp_no": float(lp_n),
                    "mass": float(mass),
                })
                del out, inp
                if i % 100 == 0 or i == len(run_df):
                    print(f"    [{cond_name}] {i}/{len(run_df)} ({time.monotonic() - t0:.1f}s)", flush=True)
        df_out = pd.DataFrame(rows)
        if limit is None:
            df_out.to_parquet(ckpt_p, index=False)
        return df_out

    print(f"\n[2B] Loading base {model_id} in strict native CUDA bfloat16...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id, token=hf_token)
    try:
        base_model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto", token=hf_token
        )
    except TypeError:
        base_model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto", token=hf_token
        )

    dfs = [
        _run_cond(base_model, processor, "zs_mg4_256", 256, True, False),
        _run_cond(base_model, processor, "zs_mg4_448", 448, False, False),
        _run_cond(base_model, processor, "zs_mg4_768_fixedmod", 768, False, True),
    ]

    assert adapter_dir.exists(), f"Missing frozen LoRA adapter dir: {adapter_dir}"
    print(f"\n[2B] Loading frozen Tier-A LoRA adapter from {adapter_dir}...", flush=True)
    lora_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    lora_model.eval()
    dfs.append(_run_cond(lora_model, processor, "lora_mg4_256", 256, True, False))
    dfs.append(_run_cond(lora_model, processor, "lora_mg4_448_fixedmod", 448, False, True))

    merged = pd.concat(dfs, ignore_index=True)
    if limit is None:
        final_p = out_dir / "vlm500_medgemma4b_res_mod_parity.parquet"
        merged.to_parquet(final_p, index=False)
        print(f"\n[2B] Saved {final_p} ({len(merged)} rows)", flush=True)
        # Quick summary printout
        y_map = pool_df.set_index("lesion_uid")["malignancy_binary"].to_dict() if "malignancy_binary" in pool_df.columns else {}
        if y_map:
            for cname, g in merged.groupby("condition"):
                yv = np.array([y_map[u] for u in g["lesion_uid"]])
                auc = roc_auc_score(yv, g["logit_diff"].to_numpy())
                print(f"    SUMMARY {cname}: VLM-500 AUROC = {auc:.4f}", flush=True)
    else:
        print(f"[SMOKE 2B PASS] {len(merged)} rows across 5 conditions.", flush=True)

    del lora_model, base_model
    torch.cuda.empty_cache()


def run_binary_ablation(
    root: Path,
    master_parquet: Path,
    out_dir: Path,
    backbones: list[str],
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 3e-4,
    lora_lr: float = 1e-4,
    lora_r: int = 16,
    seed: int = 42,
    limit: Optional[int] = None,
) -> None:
    """Control 2A: Pure binary-only LoRA DualViewFusionNet + post-hoc frozen 11-class linear probe."""
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from backend.core.schemas import BackboneId
    from backend.models.backbone_adapter import BackboneAdapter
    from backend.models.dual_stream import DX11_TO_INDEX, DualViewFusionNet, MALIGNANT_11_INDICES
    from scripts.train_multiview import MasterIndexDataset, _clone_cpu_state, encode_active_views

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16

    df = pd.read_parquet(master_parquet).copy()
    # Fix relative paths to root if needed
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
    # Strict LODO firewall assertions
    assert set(train_df["source_dataset"].unique()).issubset(TIER_A_DS), "LEAKAGE: Tier-B in train!"
    assert set(val_df["source_dataset"].unique()).issubset(TIER_A_DS), "LEAKAGE: Tier-B in val!"
    assert not (set(train_df["source_dataset"].unique()) & TIER_B_DS)
    assert len(set(train_df["patient_uid"]) & set(df[df["split"] == "test"]["patient_uid"])) == 0

    if limit is not None:
        train_df = train_df.head(limit).copy()
        val_df = val_df.head(max(16, limit)).copy()
        eval_df = df[df["split"].isin(["train", "val", "cal", "test"])].groupby("split", group_keys=False).head(max(16, limit)).copy()
        epochs = 1
    else:
        eval_df = df[df["split"].isin(["train", "val", "cal", "test"])].copy()

    out_dir.mkdir(parents=True, exist_ok=True)
    val_to_idx = {str(k.value).strip().lower(): int(v) for k, v in DX11_TO_INDEX.items()}
    mel_idx = int(val_to_idx["mel"])
    mal11_indices = list(MALIGNANT_11_INDICES)
    per_bb_frames: dict[str, pd.DataFrame] = {}

    for bb_name in backbones:
        ckpt_pred_p = out_dir / f"_ckpt_binonly_{bb_name}.parquet"
        ckpt_pt_p = out_dir / f"binonly_{bb_name}.pt"
        if limit is None and ckpt_pred_p.exists():
            prev = pd.read_parquet(ckpt_pred_p)
            if len(prev) == len(eval_df):
                print(f"\n[2A SKIP] Reusing completed binary-only predictions {ckpt_pred_p} ({len(prev)} rows)", flush=True)
                per_bb_frames[bb_name] = prev
                continue

        print(f"\n[2A] Training PURE BINARY-ONLY Rank-{lora_r} LoRA {bb_name} (lambda_11=0, lambda_cons=0, epochs={epochs})...", flush=True)
        bb_id = BackboneId(bb_name)
        backbone = BackboneAdapter(backbone_id=bb_id, pretrained=True, device=dev)
        for p in backbone.parameters():
            p.requires_grad = False
        backbone.apply_lora(lora_r=lora_r)

        fusion = DualViewFusionNet(backbone_dim=backbone.embed_dim).to(dev)
        # Freeze unused 11-class head so literally zero parameters/gradients touch it
        for p in fusion.head_11class.parameters():
            p.requires_grad = False

        train_ds = MasterIndexDataset(train_df, preprocess_fn=backbone.preprocess, is_train=True)
        val_ds = MasterIndexDataset(val_df, preprocess_fn=backbone.preprocess, is_train=False)
        nw = 0 if limit is not None else min(4, os.cpu_count() or 2)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=(dev.type == "cuda"))
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=(dev.type == "cuda"))

        lora_params = [p for p in backbone.parameters() if p.requires_grad]
        fusion_params = [p for p in fusion.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [{"params": fusion_params, "lr": lr}, {"params": lora_params, "lr": lora_lr}],
            weight_decay=1e-2,
        )
        total_steps = max(1, len(train_loader) * epochs)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

        best_score = -1e9
        best_snap: Optional[dict[str, Any]] = None
        t0 = time.monotonic()

        for ep in range(1, epochs + 1):
            fusion.train()
            backbone.train()
            loss_sum = 0.0
            for batch in train_loader:
                mod_mask = batch["modality_mask"].to(dev, non_blocking=True)
                x_derm = batch["x_derm"].to(dev, non_blocking=True)
                x_clin = batch["x_clin"].to(dev, non_blocking=True)
                derm_cls, clin_cls = encode_active_views(backbone, x_derm, x_clin, mod_mask, dev, amp_dtype)
                out = fusion(
                    derm_cls=derm_cls,
                    clin_cls=clin_cls,
                    modality_mask=mod_mask,
                    age_norm=batch["age_norm"].to(dev, non_blocking=True),
                    sex_id=batch["sex_id"].to(dev, non_blocking=True),
                    site_id=batch["site_id"].to(dev, non_blocking=True),
                    domain_id=batch["domain_id"].to(dev, non_blocking=True),
                )
                # PURE BINARY BCE ONLY (ZERO 11-class, ZERO consistency, ZERO QC/concept!)
                loss = F.cross_entropy(out["logits_mal"], batch["y_mal"].to(dev, non_blocking=True).long())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fusion_params + lora_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                loss_sum += float(loss.item())

            fusion.eval()
            backbone.eval()
            v_logits, v_y = [], []
            with torch.inference_mode():
                for batch in val_loader:
                    mod_mask = batch["modality_mask"].to(dev, non_blocking=True)
                    derm_cls, clin_cls = encode_active_views(
                        backbone,
                        batch["x_derm"].to(dev, non_blocking=True),
                        batch["x_clin"].to(dev, non_blocking=True),
                        mod_mask,
                        dev,
                        amp_dtype,
                    )
                    out = fusion(
                        derm_cls=derm_cls,
                        clin_cls=clin_cls,
                        modality_mask=mod_mask,
                        age_norm=batch["age_norm"].to(dev, non_blocking=True),
                        sex_id=batch["sex_id"].to(dev, non_blocking=True),
                        site_id=batch["site_id"].to(dev, non_blocking=True),
                        domain_id=batch["domain_id"].to(dev, non_blocking=True),
                    )
                    v_logits.append(out["logits_mal"].float().cpu())
                    v_y.append(batch["y_mal"].cpu())
            cat_vl = torch.cat(v_logits, dim=0)
            cat_vy = torch.cat(v_y, dim=0).numpy()
            vp = torch.softmax(cat_vl, dim=-1)[:, 1].numpy()
            v_auc = float(roc_auc_score(cat_vy, vp)) if len(np.unique(cat_vy)) >= 2 else 0.5
            print(f"  [{bb_name}] ep {ep}/{epochs} loss={loss_sum/max(1,len(train_loader)):.4f} val_auc={v_auc:.4f} ({time.monotonic()-t0:.1f}s)", flush=True)
            if v_auc >= best_score:
                best_score = v_auc
                best_snap = {"fusion": _clone_cpu_state(fusion), "lora": backbone.extract_lora_state_dict()}

        assert best_snap is not None
        fusion.load_state_dict(best_snap["fusion"], strict=True)
        backbone.vision_model.load_state_dict(best_snap["lora"], strict=False)
        if limit is None:
            torch.save(
                {
                    "backbone_id": bb_name,
                    "backbone_dim": backbone.embed_dim,
                    "binary_only_ablation": True,
                    "lora_r": lora_r,
                    "fusion_state_dict": best_snap["fusion"],
                    "backbone_lora_state_dict": best_snap["lora"],
                },
                ckpt_pt_p,
            )

        # Extract binary logits + frozen 512-D z_joint across all eval splits
        eval_ds = MasterIndexDataset(eval_df, preprocess_fn=backbone.preprocess, is_train=False)
        eval_loader = DataLoader(eval_ds, batch_size=64, shuffle=False, num_workers=nw, pin_memory=(dev.type == "cuda"))
        fusion.eval()
        backbone.eval()
        all_lm, all_z = [], []
        with torch.inference_mode():
            for batch in eval_loader:
                mod_mask = batch["modality_mask"].to(dev, non_blocking=True)
                derm_cls, clin_cls = encode_active_views(
                    backbone,
                    batch["x_derm"].to(dev, non_blocking=True),
                    batch["x_clin"].to(dev, non_blocking=True),
                    mod_mask,
                    dev,
                    amp_dtype,
                )
                out = fusion(
                    derm_cls=derm_cls,
                    clin_cls=clin_cls,
                    modality_mask=mod_mask,
                    age_norm=batch["age_norm"].to(dev, non_blocking=True),
                    sex_id=batch["sex_id"].to(dev, non_blocking=True),
                    site_id=batch["site_id"].to(dev, non_blocking=True),
                    domain_id=batch["domain_id"].to(dev, non_blocking=True),
                )
                all_lm.append(out["logits_mal"].float().cpu().numpy())
                all_z.append(out["z_joint"].float().cpu().numpy())

        lm_arr = np.concatenate(all_lm, axis=0)
        z_arr = np.concatenate(all_z, axis=0)
        bin_logit_diff = (lm_arr[:, 1] - lm_arr[:, 0]).astype(np.float64)

        # Fit post-hoc 11-class linear probe STRICTLY on Tier-A split=='train' frozen z_joint!
        y11_all = np.array([
            val_to_idx[str(v).strip().lower()]
            if (pd.notna(v) and str(v).strip().lower() in val_to_idx)
            else -1
            for v in eval_df["dx_11class"]
        ])
        tr_mask = (eval_df["split"].to_numpy() == "train") & (y11_all >= 0)
        assert tr_mask.sum() >= (4 if limit else 4000), f"Too few labeled train rows for 11-class probe: {tr_mask.sum()}"
        probe = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
        probe.fit(z_arr[tr_mask], y11_all[tr_mask])
        probe_logits = probe.decision_function(z_arr)
        probe_classes = list(probe.classes_)
        if probe_logits.ndim == 1:
            probe_logits = np.stack([-probe_logits, probe_logits], axis=1)
        # Map to full 11-class logit matrix
        full_probe_logits = np.full((len(eval_df), 11), -20.0, dtype=np.float64)
        for ci, cls_id in enumerate(probe_classes):
            full_probe_logits[:, int(cls_id)] = probe_logits[:, ci]
        probe_probs = softmax(full_probe_logits, axis=1)
        p_mal11_probe = probe_probs[:, mal11_indices].sum(axis=1)
        l_mel_probe = full_probe_logits[:, mel_idx]
        p_mel_probe = probe_probs[:, mel_idx]

        # Fit validation temperature on biopsy-proven in-scope Tier-A val rows
        v_mask = (
            (eval_df["split"].to_numpy() == "val")
            & (eval_df["biopsy_proven"].fillna(False).to_numpy().astype(bool))
            & (eval_df["anatomical_domain"].to_numpy() != "OUT_OF_SCOPE_NAIL_MUCOSAL")
        )
        t_bin = _fit_temp_1d(bin_logit_diff[v_mask], eval_df.loc[v_mask, "malignancy_binary"].to_numpy().astype(float)) if v_mask.sum() >= 10 else 1.0

        bb_out = pd.DataFrame({
            "lesion_uid": eval_df["lesion_uid"].astype(str).to_numpy(),
            "split": eval_df["split"].astype(str).to_numpy(),
            "source_dataset": eval_df["source_dataset"].astype(str).to_numpy(),
            "malignancy_binary": eval_df["malignancy_binary"].to_numpy().astype(int),
            "is_val_clean": v_mask.astype(bool),
            f"bin_logit_{bb_name}": bin_logit_diff,
            f"p_bin_{bb_name}": expit(bin_logit_diff / t_bin),
            f"t_bin_{bb_name}": float(t_bin),
            f"l_mel_probe_{bb_name}": l_mel_probe,
            f"p_mel_probe_{bb_name}": p_mel_probe,
            f"p_mal11_probe_{bb_name}": p_mal11_probe,
        })
        if limit is None:
            bb_out.to_parquet(ckpt_pred_p, index=False)
        per_bb_frames[bb_name] = bb_out
        del backbone, fusion
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Merge all backbones and compute equal-logit ensemble
    base_cols = ["lesion_uid", "split", "source_dataset", "malignancy_binary", "is_val_clean"]
    merged = per_bb_frames[backbones[0]].copy()
    for bb_name in backbones[1:]:
        extra = [c for c in per_bb_frames[bb_name].columns if c not in base_cols]
        merged = merged.merge(per_bb_frames[bb_name][["lesion_uid"] + extra], on="lesion_uid", how="inner")

    # Equal-logit ensemble of binary-only binary heads + frozen probes
    eq_bin_logit = np.mean([merged[f"bin_logit_{b}"].to_numpy() for b in backbones], axis=0)
    eq_l_mel_probe = np.mean([merged[f"l_mel_probe_{b}"].to_numpy() for b in backbones], axis=0)
    eq_p_mal11_probe = np.mean([merged[f"p_mal11_probe_{b}"].to_numpy() for b in backbones], axis=0)

    v_mask = merged["is_val_clean"].to_numpy().astype(bool)
    t_eq = _fit_temp_1d(eq_bin_logit[v_mask], merged.loc[v_mask, "malignancy_binary"].to_numpy().astype(float)) if v_mask.sum() >= 10 else 1.0
    merged["bin_logit_eq"] = eq_bin_logit
    merged["p_bin_eq"] = expit(eq_bin_logit / t_eq)
    merged["t_bin_eq"] = float(t_eq)
    merged["l_mel_probe_eq"] = eq_l_mel_probe
    merged["p_mal11_probe_eq"] = eq_p_mal11_probe
    merged = merged.drop(columns=["is_val_clean"])

    if limit is None:
        final_p = out_dir / "binary_only_ablation_predictions.parquet"
        merged.to_parquet(final_p, index=False)
        print(f"\n[2A] Saved {final_p} ({len(merged)} rows)", flush=True)
        # Print headline test melanoma-vs-benign AUROC comparison!
        meta = df[["lesion_uid", "dx_11class", "biopsy_proven", "anatomical_domain"]].copy()
        te = merged[merged["split"] == "test"].merge(meta, on="lesion_uid", how="left")
        te = te[(te["biopsy_proven"] == True) & (te["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")].copy()  # noqa: E712
        mvb = te[(te["dx_11class"] == "MEL") | (te["malignancy_binary"] == 0)].copy()
        y_m = (mvb["dx_11class"] == "MEL").astype(int).to_numpy()
        print(
            f"  [2A HEADLINE] Test Overall Mal AUROC: BinOnly-BinHead={roc_auc_score(te['malignancy_binary'], te['p_bin_eq']):.4f}, "
            f"BinOnly-Probe11={roc_auc_score(te['malignancy_binary'], te['p_mal11_probe_eq']):.4f}",
            flush=True,
        )
        print(
            f"  [2A HEADLINE] Test Mel-vs-Ben AUROC (n={len(mvb)}): "
            f"BinOnly-BinHead={roc_auc_score(y_m, mvb['p_bin_eq']):.4f} -> "
            f"BinOnly-FrozenProbe l_mel={roc_auc_score(y_m, mvb['l_mel_probe_eq']):.4f}",
            flush=True,
        )
    else:
        print(f"[SMOKE 2A PASS] {len(merged)} rows across {backbones}.", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Nature Communications Track 2 GPU Controls (Binary-Only Ablation + MedGemma-4B Resolution/Modality Parity).")
    ap.add_argument("--project-root", type=Path, default=Path("."))
    ap.add_argument("--master-parquet", type=Path, default=Path("data/processed/master_index.parquet"))
    ap.add_argument("--pool-parquet", type=Path, default=Path("data/processed/vlm500_pool.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/natcomm_phase2_outputs"))
    ap.add_argument("--adapter-dir", type=Path, default=Path("data/processed/natcomm_phase2_outputs/medgemma4b_tierA_lora_best"))
    ap.add_argument("--tasks", nargs="+", choices=["binary_ablation", "res_parity"], default=["res_parity", "binary_ablation"])
    ap.add_argument("--backbones", nargs="+", default=["dermfm_zero", "dermlip_panderm", "dinov2_vitb14"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    root = args.project_root.resolve()
    mi_p = args.master_parquet if args.master_parquet.is_absolute() else root / args.master_parquet
    pool_p = args.pool_parquet if args.pool_parquet.is_absolute() else root / args.pool_parquet
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    adapter_dir = args.adapter_dir if args.adapter_dir.is_absolute() else root / args.adapter_dir

    mi = pd.read_parquet(mi_p)
    pool_df = pd.read_parquet(pool_p)

    tr = mi[mi["split"] == "train"]
    assert set(tr["source_dataset"].unique()).issubset(TIER_A_DS), "LEAKAGE: Tier-B in train!"
    assert len(set(tr["patient_uid"]) & set(mi[mi["split"] == "test"]["patient_uid"])) == 0
    if args.dry_run:
        print(
            f"[DRY-RUN PASS] Track 2 Controls verified: train={len(tr)} (0 Tier-B), "
            f"vlm500={len(pool_df)}, adapter_exists={adapter_dir.exists()}, tasks={args.tasks}",
            flush=True,
        )
        return 0

    if "res_parity" in args.tasks:
        run_res_parity(root=root, pool_df=pool_df, out_dir=out_dir, adapter_dir=adapter_dir, limit=args.limit)
    if "binary_ablation" in args.tasks:
        run_binary_ablation(
            root=root,
            master_parquet=mi_p,
            out_dir=out_dir,
            backbones=args.backbones,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lora_r=args.lora_r,
            limit=args.limit,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
