from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import fisher_exact, norm, pearsonr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset

from backend.core.dependencies import resolve_device
from backend.core.schemas import (
    AnalyzeResponse,
    AnatomicalDomain,
    Arm2FrontierVLMPayload,
    BackboneId,
    Modality,
    QCStatus,
    StudyArm,
    TIER_B_LODO_DATASETS,
    TriageAction,
    derive_fst_stratum,
)
from backend.models.backbone_adapter import BackboneAdapter
from backend.models.qc_artifact_gate import (
    MONET_ARTIFACT_NAMES,
    QCArtifactMLP,
    compute_qc_mlp_loss,
    extract_monet_targets,
)
from backend.services.conformal_referral import MondrianConformalCalibrator
from backend.services.rag_scribe import GuidelineRetriever
from scripts.compute_paper_stats import _ci_pair, _cluster_bootstrap_indices
from scripts.train_multiview import _prep_image_fast

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
WEIGHTS_DIR = PROJECT_ROOT / "data" / "weights"
STUDY_CACHE_DIR = PROJECT_ROOT / "data" / "study_cache"
PAPER_STATS_PATH = PROCESSED_DIR / "paper_stats_verified.json"
MONET_EMB_CACHE = PROCESSED_DIR / "dermfm_monet_embs_cache.pt"
MONET_CKPT_OUT = WEIGHTS_DIR / "qc_artifact_mlp_dermfm_zero_retrained.pt"
MEDSAM_VAL_CACHE = PROCESSED_DIR / "audit_medsam_qc_val.parquet"


# ---------------------------------------------------------------------------
# Fast DeLong test (Sun & Xu 2014) for paired ROC AUROC comparison
# ---------------------------------------------------------------------------
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = midranks
    return out


def _fast_delong(preds_sorted: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    n = preds_sorted.shape[1] - m
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, m + n), dtype=np.float64)
    for r in range(k):
        tx[r] = _compute_midrank(pos[r])
        ty[r] = _compute_midrank(neg[r])
        tz[r] = _compute_midrank(preds_sorted[r])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01) if k > 1 else np.atleast_2d(np.var(v01, ddof=1))
    sy = np.cov(v10) if k > 1 else np.atleast_2d(np.var(v10, ddof=1))
    cov = sx / m + sy / n
    return aucs, np.atleast_2d(cov)


def paired_delong_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    m = len(pos_idx)
    order = np.concatenate([pos_idx, neg_idx])
    preds = np.vstack([np.asarray(score_a, dtype=np.float64)[order], np.asarray(score_b, dtype=np.float64)[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-18:
        return {"auroc_a": float(aucs[0]), "auroc_b": float(aucs[1]), "delta_auroc": diff, "se": 0.0, "z": 0.0, "p_value": 1.0}
    se = math.sqrt(var)
    z = diff / se
    p_val = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return {"auroc_a": float(aucs[0]), "auroc_b": float(aucs[1]), "delta_auroc": diff, "se": float(se), "z": float(z), "p_value": p_val}


# ---------------------------------------------------------------------------
# Stage 1: Retrain ONLY QCArtifactMLP with fixed MONET key aliases
# ---------------------------------------------------------------------------
def _primary_path(row: Any) -> str:
    d = row.derm_image_path
    if pd.notna(d) and str(d).strip():
        return str(d)
    return str(row.clin_image_path)


def _mod_onehot_matrix(modalities: list[str]) -> torch.Tensor:
    mp = {
        Modality.DERMOSCOPIC.value: [1.0, 0.0, 0.0],
        Modality.CLINICAL.value: [0.0, 1.0, 0.0],
        Modality.PAIRED.value: [0.0, 0.0, 1.0],
    }
    return torch.tensor([mp[str(m)] for m in modalities], dtype=torch.float32)


def _parse_monet_matrix(df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(df)
    tgt = np.zeros((n, 7), dtype=np.float32)
    msk = np.zeros((n, 7), dtype=np.float32)
    for i, raw in enumerate(df["monet_json"].tolist()):
        if pd.notna(raw) and str(raw).strip():
            t, m, _ = extract_monet_targets(json.loads(str(raw)))
            tgt[i] = t
            msk[i] = m
    return torch.from_numpy(tgt), torch.from_numpy(msk)


def audit_and_retrain_monet_mlp(existing_stats: dict[str, Any]) -> dict[str, Any]:
    print("[Stage 1/4] Retraining tiny 2-layer QCArtifactMLP with fixed MONET key aliases...", flush=True)
    device = resolve_device()
    clean_df = pd.read_parquet(PROCESSED_DIR / "master_index_clean_eval.parquet")

    milk_train = clean_df[(clean_df["source_dataset"] == "milk10k") & (clean_df["split"] == "train")].reset_index(drop=True)
    milk_val = clean_df[(clean_df["source_dataset"] == "milk10k") & (clean_df["split"] == "val")].reset_index(drop=True)
    # In-scope biopsy-proven held-out test sets
    milk_test = clean_df[
        (clean_df["source_dataset"] == "milk10k")
        & (clean_df["split"] == "test")
        & (clean_df["biopsy_proven"] == True)  # noqa: E712
        & (clean_df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
    ].reset_index(drop=True)
    ddi_test = clean_df[
        (clean_df["source_dataset"] == "ddi")
        & (clean_df["split"] == "test")
        & (clean_df["biopsy_proven"] == True)  # noqa: E712
        & (clean_df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
    ].reset_index(drop=True)
    ddi2_test = clean_df[
        (clean_df["source_dataset"] == "ddi2")
        & (clean_df["split"] == "test")
        & (clean_df["biopsy_proven"] == True)  # noqa: E712
        & (clean_df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
    ].reset_index(drop=True)

    print(f"      Splits: milk_train={len(milk_train)}, milk_val={len(milk_val)}, milk_test={len(milk_test)}, ddi_test={len(ddi_test)}, ddi2_test={len(ddi2_test)}", flush=True)

    if MONET_EMB_CACHE.exists():
        print(f"      Reusing cached embeddings: {MONET_EMB_CACHE.name}", flush=True)
        cache = torch.load(MONET_EMB_CACHE, map_location="cpu", weights_only=False)
        embed_dim = int(cache["embed_dim"])
    else:
        ckpt = torch.load(WEIGHTS_DIR / "v2_dermfm_zero.pt", map_location=device, weights_only=False)
        bb = BackboneAdapter(BackboneId.DERMFM_ZERO, pretrained=True, image_size=224, device=device).eval()
        bb.load_lora_state_dict(
            ckpt["backbone_lora_state_dict"],
            lora_r=int(ckpt.get("lora_r", 16)),
            lora_alpha=int(ckpt.get("lora_alpha", 32)),
            target_modules=list(ckpt.get("lora_target_modules", ["qkv", "proj"])),
        )
        bb.eval()
        embed_dim = int(bb.embed_dim)

        def _enc(df_part: pd.DataFrame, tag: str) -> torch.Tensor:
            paths = [_primary_path(r) for r in df_part.itertuples(index=False)]
            out = torch.zeros((len(paths), embed_dim), dtype=torch.float32)
            t0 = time.monotonic()
            with torch.no_grad():
                for start in range(0, len(paths), 64):
                    chunk = paths[start : start + 64]
                    x = torch.stack([_prep_image_fast(p, bb.preprocess) for p in chunk], dim=0).to(device)
                    feat, _ = bb.encode_image(x)
                    out[start : start + len(chunk)] = feat.detach().cpu().float()
            print(f"        Encoded {tag}: {len(paths)} imgs in {time.monotonic() - t0:.1f}s", flush=True)
            return out

        cache = {
            "embed_dim": embed_dim,
            "milk_train": _enc(milk_train, "milk_train"),
            "milk_val": _enc(milk_val, "milk_val"),
            "milk_test": _enc(milk_test, "milk_test"),
            "ddi_test": _enc(ddi_test, "ddi_test"),
            "ddi2_test": _enc(ddi2_test, "ddi2_test"),
        }
        torch.save(cache, MONET_EMB_CACHE)
        del bb
        if device.type == "mps":
            torch.mps.empty_cache()

    # Prepare Tier-A MILK10k train/val tensors (STRICTLY never DDI/DDI-2)
    x_tr, m_tr = cache["milk_train"], _mod_onehot_matrix(milk_train["modality"].tolist())
    y_tr, mk_tr = _parse_monet_matrix(milk_train)
    x_va, m_va = cache["milk_val"], _mod_onehot_matrix(milk_val["modality"].tolist())
    y_va, mk_va = _parse_monet_matrix(milk_val)
    print(f"      Valid target counts per attr on MILK10k train: {mk_tr.sum(dim=0).int().tolist()}", flush=True)

    torch.manual_seed(42)
    np.random.seed(42)
    mlp = QCArtifactMLP(embed_dim=embed_dim, hidden_dim=128).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
    ds_tr = TensorDataset(x_tr, m_tr, y_tr, mk_tr)
    dl_tr = DataLoader(ds_tr, batch_size=128, shuffle=True)

    zero_ruler = torch.zeros(len(x_va), dtype=torch.float32, device=device)
    false_ruler = torch.zeros(len(x_va), dtype=torch.bool, device=device)
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = {}

    for epoch in range(1, 41):
        mlp.train()
        for bx, bm, by, bmk in dl_tr:
            bx, bm, by, bmk = bx.to(device), bm.to(device), by.to(device), bmk.to(device)
            opt.zero_grad()
            logits = mlp(bx, bm)
            zr = torch.zeros(len(bx), dtype=torch.float32, device=device)
            fr = torch.zeros(len(bx), dtype=torch.bool, device=device)
            loss = compute_qc_mlp_loss(logits, by, bmk, zr, fr)
            loss.backward()
            opt.step()

        mlp.eval()
        with torch.no_grad():
            vlogits = mlp(x_va.to(device), m_va.to(device))
            vloss = float(compute_qc_mlp_loss(vlogits, y_va.to(device), mk_va.to(device), zero_ruler, false_ruler).item())
        if vloss < best_val:
            best_val = vloss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}

    mlp.load_state_dict(best_state, strict=True)
    mlp.eval()
    torch.save(
        {
            "state_dict": best_state,
            "embed_dim": embed_dim,
            "hidden_dim": 128,
            "trained_on": "milk10k_train_only_fixed_monet_aliases",
            "ruler_head_trained": False,
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
            "seed": 42,
        },
        MONET_CKPT_OUT,
    )
    print(f"      Saved retrained MLP -> {MONET_CKPT_OUT.name} (best_epoch={best_epoch}, val_loss={best_val:.4f})", flush=True)

    # Evaluate on held-out MILK10k test (all 7 attrs), zero-shot DDI-2 (pen_ink), and warning rates
    def _predict_probs(emb: torch.Tensor, mods: list[str]) -> np.ndarray:
        oh = _mod_onehot_matrix(mods).to(device)
        with torch.no_grad():
            return torch.sigmoid(mlp(emb.to(device), oh)).cpu().numpy()

    p_milk = _predict_probs(cache["milk_test"], milk_test["modality"].tolist())
    p_ddi = _predict_probs(cache["ddi_test"], ddi_test["modality"].tolist())
    p_ddi2 = _predict_probs(cache["ddi2_test"], ddi2_test["modality"].tolist())

    y_milk_np, mk_milk_np = _parse_monet_matrix(milk_test)
    y_milk_np, mk_milk_np = y_milk_np.numpy(), mk_milk_np.numpy()
    per_attr: dict[str, Any] = {}
    for a_idx, attr in enumerate(MONET_ARTIFACT_NAMES[:7]):
        valid = mk_milk_np[:, a_idx] > 0.5
        ya = y_milk_np[valid, a_idx]
        pa = p_milk[valid, a_idx]
        yb = (ya >= 0.5).astype(int)
        r_val = float(pearsonr(ya, pa).statistic) if len(ya) >= 10 and np.std(ya) > 0 and np.std(pa) > 0 else None
        auroc_val = float(roc_auc_score(yb, pa)) if len(np.unique(yb)) == 2 else None
        per_attr[attr] = {
            "n": int(len(ya)),
            "n_pos_ge_05": int(np.sum(yb == 1)),
            "mean_target": float(np.mean(ya)),
            "mean_pred": float(np.mean(pa)),
            "mae": float(np.mean(np.abs(ya - pa))),
            "pearson_r": r_val,
            "auroc_bin05": auroc_val,
            "trained_in_checkpoint": True,
        }

    # Zero-shot external DDI-2 pen_ink validation (index 6)
    y_ddi2_np, mk_ddi2_np = _parse_monet_matrix(ddi2_test)
    y_ddi2_np, mk_ddi2_np = y_ddi2_np.numpy(), mk_ddi2_np.numpy()
    v_ink = mk_ddi2_np[:, 6] > 0.5
    yi = y_ddi2_np[v_ink, 6]
    pi = p_ddi2[v_ink, 6]
    yib = (yi >= 0.5).astype(int)
    ddi2_pen_ink = {
        "n": int(len(yi)),
        "n_pos_ge_05": int(np.sum(yib == 1)),
        "mean_target": float(np.mean(yi)),
        "mean_pred": float(np.mean(pi)),
        "mae": float(np.mean(np.abs(yi - pi))),
        "pearson_r": float(pearsonr(yi, pi).statistic) if np.std(yi) > 0 and np.std(pi) > 0 else None,
        "auroc_bin05": float(roc_auc_score(yib, pi)) if len(np.unique(yib)) == 2 else None,
    }

    def _warn(probs: np.ndarray, is_clin: bool) -> dict[str, Any]:
        # Matches evaluate_qc_gate: derm/paired uses (pen_ink, gel_water_drop, hair); clin uses (pen_ink, hair)
        q_art = np.maximum(probs[:, 6], probs[:, 1]) if is_clin else np.max(probs[:, [6, 5, 1]], axis=1)
        return {
            "n": int(len(probs)),
            "n_warn_ge_045": int(np.sum(q_art >= 0.45)),
            "warn_rate_ge_045": float(np.mean(q_art >= 0.45)),
            "n_warn_ge_075": int(np.sum(q_art >= 0.75)),
            "warn_rate_ge_075": float(np.mean(q_art >= 0.75)),
            "mean_q_art": float(np.mean(q_art)),
        }

    old_warn = existing_stats["pipeline_module_audits"]["monet_artifact_mlp"]["warning_rates"]
    macro_auroc_7 = float(np.mean([v["auroc_bin05"] for v in per_attr.values() if v["auroc_bin05"] is not None]))
    macro_r_7 = float(np.mean([v["pearson_r"] for v in per_attr.values() if v["pearson_r"] is not None]))
    print(f"      7-attr MILK10k macro AUROC={macro_auroc_7:.4f}, macro r={macro_r_7:.4f} | gel={per_attr['gel_water_drop']['auroc_bin05']:.4f}, pen_ink={per_attr['pen_ink']['auroc_bin05']:.4f}", flush=True)
    print(f"      DDI-2 zero-shot pen_ink AUROC={ddi2_pen_ink['auroc_bin05']:.4f}, n_pos={ddi2_pen_ink['n_pos_ge_05']}/{ddi2_pen_ink['n']}", flush=True)
    w_milk, w_ddi, w_ddi2 = _warn(p_milk, False), _warn(p_ddi, True), _warn(p_ddi2, True)
    print(f"      Warning >=0.45: MILK10k {100*w_milk['warn_rate_ge_045']:.1f}% (was {100*old_warn['milk10k']['warn_rate']:.1f}%), DDI {100*w_ddi['warn_rate_ge_045']:.1f}% (was {100*old_warn['ddi']['warn_rate']:.1f}%), DDI-2 {100*w_ddi2['warn_rate_ge_045']:.1f}% (was {100*old_warn['ddi2']['warn_rate']:.1f}%)", flush=True)

    return {
        "trained_on": "Tier-A MILK10k train only (3,144 lesions; early stopping on MILK10k val 524); zero DDI/DDI-2 supervision",
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "ruler_head_trained": False,
        "checkpoint_file": MONET_CKPT_OUT.name,
        "milk10k_attributes": per_attr,
        "macro_auroc_7attr": macro_auroc_7,
        "macro_pearson_r_7attr": macro_r_7,
        "ddi2_zero_shot_pen_ink": ddi2_pen_ink,
        "warning_rates": {"milk10k": w_milk, "ddi": w_ddi, "ddi2": w_ddi2},
        "pre_fix_warning_rates_ge_045": {
            "milk10k": float(old_warn["milk10k"]["warn_rate"]),
            "ddi": float(old_warn["ddi"]["warn_rate"]),
            "ddi2": float(old_warn["ddi2"]["warn_rate"]),
        },
    }


# ---------------------------------------------------------------------------
# Stage 2: MedSAM QC End-to-End Audit + Leakage-Free val-Calibrated Gate
# ---------------------------------------------------------------------------
def _fit_full_conformal(pred_df: pd.DataFrame) -> MondrianConformalCalibrator:
    bp = pred_df[
        (pred_df["biopsy_proven"] == True)  # noqa: E712
        & (pred_df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
    ].copy()
    cal_df = bp[bp["split"] == "cal"].copy()
    cal = MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=True)
    fsts = [derive_fst_stratum(int(v) if pd.notna(v) else None) for v in cal_df["fst_clinician"]]
    cal.fit(
        p_mal=cal_df["p_mal"].to_numpy(dtype=np.float64),
        y_mal=cal_df["malignancy_binary"].to_numpy(dtype=np.int64),
        modalities=[Modality(str(m)) for m in cal_df["modality"]],
        anatomical_domains=[AnatomicalDomain(str(d)) for d in cal_df["anatomical_domain"]],
        fst_strata=fsts,
    )
    tb = cal_df[cal_df["source_dataset"].astype(str).str.lower().isin(TIER_B_LODO_DATASETS)]
    if not tb.empty:
        tb_fsts = [derive_fst_stratum(int(v) if pd.notna(v) else None) for v in tb["fst_clinician"]]
        cal.fit_cross_conformal_cv_plus(
            p_mal=tb["p_mal"].to_numpy(dtype=np.float64),
            y_mal=tb["malignancy_binary"].to_numpy(dtype=np.int64),
            patient_uids=tb["patient_uid"].astype(str).tolist(),
            modalities=[Modality(str(m)) for m in tb["modality"]],
            anatomical_domains=[AnatomicalDomain(str(d)) for d in tb["anatomical_domain"]],
            fst_strata=tb_fsts,
            only_underpowered_below=19,
        )
    return cal


def _qc_partition_metrics(sub: pd.DataFrame) -> dict[str, Any]:
    n = int(len(sub))
    if n == 0:
        return {"n": 0}
    y = sub["malignancy_binary"].to_numpy(dtype=np.int64)
    p = sub["p_mal"].to_numpy(dtype=np.float64)
    pids = sub["patient_uid"].astype(str).to_numpy()
    ref = sub["conf_referred"].to_numpy(dtype=np.int64)
    abst = sub["conf_abstain"].to_numpy(dtype=np.int64)
    tp = int(np.sum((y == 1) & (ref == 1)))
    fn = int(np.sum((y == 1) & (ref == 0)))
    tn = int(np.sum((y == 0) & (ref == 0)))
    fp = int(np.sum((y == 0) & (ref == 1)))
    auroc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    b_auc = []
    if auroc is not None:
        for idx in _cluster_bootstrap_indices(pids, 1000, seed=42):
            if len(np.unique(y[idx])) == 2:
                b_auc.append(float(roc_auc_score(y[idx], p[idx])))
    ci = _ci_pair(b_auc) if b_auc else {"ci_low": None, "ci_high": None}
    return {
        "n": n,
        "n_mal": tp + fn,
        "n_ben": tn + fp,
        "malignancy_prevalence": float((tp + fn) / n),
        "auroc": auroc,
        "auroc_ci_low": ci["ci_low"],
        "auroc_ci_high": ci["ci_high"],
        "conformal_sensitivity": float(tp / (tp + fn)) if (tp + fn) else None,
        "conformal_specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "conformal_abstention_rate": float(np.mean(abst)),
        "conformal_fn": fn,
        "conformal_tn": tn,
    }


def _blur_group(modality: str, domain: str) -> str:
    if modality == Modality.CLINICAL.value:
        return "CLINICAL"
    if domain == AnatomicalDomain.ACRAL_GLABROUS.value:
        return "ACRAL_DERM"
    return "NON_ACRAL_DERM_OR_PAIRED"


def audit_medsam_qc_end_to_end() -> dict[str, Any]:
    print("[Stage 2/4] MedSAM QC end-to-end audit + leakage-free val-calibrated gate...", flush=True)
    pred_df = pd.read_parquet(PROCESSED_DIR / "predictions_dermfm_zero.parquet")
    cal = _fit_full_conformal(pred_df)

    test_pred = pred_df[
        (pred_df["split"] == "test")
        & (pred_df["biopsy_proven"] == True)  # noqa: E712
        & (pred_df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
    ].copy()
    conf_ref, conf_abs = [], []
    for r in test_pred.itertuples(index=False):
        fst = derive_fst_stratum(int(r.fst_clinician) if pd.notna(r.fst_clinician) else None)
        res = cal.predict(
            p_mal=float(r.p_mal),
            modality=Modality(str(r.modality)),
            anatomical_domain=AnatomicalDomain(str(r.anatomical_domain)),
            fst_stratum=fst,
        )
        conf_ref.append(int(res.triage_action != TriageAction.LOW_RISK_MONITOR))
        conf_abs.append(int(res.triage_action == TriageAction.CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL))
    test_pred["conf_referred"] = conf_ref
    test_pred["conf_abstain"] = conf_abs

    qc_test = pd.read_parquet(PROCESSED_DIR / "audit_medsam_qc_test.parquet")
    m = qc_test.merge(
        test_pred[["lesion_uid", "patient_uid", "malignancy_binary", "p_mal", "conf_referred", "conf_abstain"]],
        on="lesion_uid",
        how="inner",
    )
    assert len(m) == 2238, f"Expected 2238 merged rows, got {len(m)}"

    # Default gate decomposition & pass/reject metrics
    gt95 = m[m["mask_area_ratio"] > 0.95]
    lt005 = m[m["mask_area_ratio"] < 0.005]
    blur_rej = m[m["flag"] == "severe_roi_blur"]
    def_pass = m[m["qc_status"] != QCStatus.RETAKE_REQUIRED.value]
    def_rej = m[m["qc_status"] == QCStatus.RETAKE_REQUIRED.value]

    default_end_to_end = {
        "qc_pass": _qc_partition_metrics(def_pass),
        "qc_reject": _qc_partition_metrics(def_rej),
        "invalid_roi_decomposition": {
            "total_invalid_roi": int(len(gt95) + len(lt005)),
            "mask_area_gt_095_closeup": int(len(gt95)),
            "mask_area_gt_095_by_dataset": {k: int(v) for k, v in gt95["source_dataset"].value_counts().items()},
            "mask_area_lt_0005_empty_or_tiny": int(len(lt005)),
            "mask_area_lt_0005_by_dataset": {k: int(v) for k, v in lt005["source_dataset"].value_counts().items()},
        },
        "severe_roi_blur_by_dataset": {k: int(v) for k, v in blur_rej["source_dataset"].value_counts().items()},
    }
    print(f"      Default QC PASS: n={len(def_pass)}, mal={default_end_to_end['qc_pass']['n_mal']}, AUROC={default_end_to_end['qc_pass']['auroc']:.4f}, FN={default_end_to_end['qc_pass']['conformal_fn']}", flush=True)
    print(f"      Default QC REJ : n={len(def_rej)}, mal={default_end_to_end['qc_reject']['n_mal']}, AUROC={default_end_to_end['qc_reject']['auroc']:.4f}, FN={default_end_to_end['qc_reject']['conformal_fn']}", flush=True)

    # Run MedSAM on internal val (N=880 in-scope rows) to calibrate blur thresholds leakage-free
    clean_df = pd.read_parquet(PROCESSED_DIR / "master_index_clean_eval.parquet")
    val_df = clean_df[
        (clean_df["split"] == "val")
        & (clean_df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
    ].reset_index(drop=True)

    if MEDSAM_VAL_CACHE.exists() and len(pd.read_parquet(MEDSAM_VAL_CACHE)) == len(val_df):
        print(f"      Reusing cached MedSAM val audit ({MEDSAM_VAL_CACHE.name})", flush=True)
        qc_val = pd.read_parquet(MEDSAM_VAL_CACHE)
    else:
        from backend.models.medsam_xai import segment_lesion_medsam
        from backend.models.qc_artifact_gate import compute_roi_blur_variance
        from segment_anything import sam_model_registry

        device = resolve_device()
        print(f"      Loading MedSAM ViT-B on {device} for internal val ({len(val_df)} images)...", flush=True)
        medsam = sam_model_registry["vit_b"](checkpoint=str(WEIGHTS_DIR / "medsam_vit_b.pth"))
        medsam.to(device=device)
        medsam.eval()
        vrows = []
        t0 = time.monotonic()
        for i, r in enumerate(val_df.itertuples(index=False)):
            p_path = _primary_path(r)
            with Image.open(Path(p_path)) as im:
                rgb_im = im.convert("RGB")
                if max(rgb_im.size) > 512:
                    rgb_im.thumbnail((512, 512), resample=Image.Resampling.BILINEAR)
                rgb = np.asarray(rgb_im, dtype=np.uint8)
            mask, area_ratio = segment_lesion_medsam(rgb, medsam)
            sigma = compute_roi_blur_variance(rgb, mask) if area_ratio >= 0.005 else float("nan")
            vrows.append(
                {
                    "lesion_uid": str(r.lesion_uid),
                    "source_dataset": str(r.source_dataset),
                    "modality": str(r.modality),
                    "anatomical_domain": str(r.anatomical_domain),
                    "mask_area_ratio": float(area_ratio),
                    "sigma_roi_sq": float(sigma) if np.isfinite(sigma) else float("nan"),
                }
            )
            if (i + 1) % 200 == 0 or (i + 1) == len(val_df):
                print(f"        MedSAM val [{i + 1}/{len(val_df)}] elapsed={time.monotonic() - t0:.1f}s", flush=True)
        qc_val = pd.DataFrame(vrows)
        qc_val.to_parquet(MEDSAM_VAL_CACHE, index=False)
        del medsam
        if device.type == "mps":
            torch.mps.empty_cache()

    # Compute leakage-free 5th-percentile val blur thresholds per (modality_group, acral_domain)
    # Note: close-up full-frame lesions (>0.95) are valid in dermoscopy, so only mask_area_ratio < 0.005 is rejected.
    qc_val["blur_group"] = [_blur_group(mo, dm) for mo, dm in zip(qc_val["modality"], qc_val["anatomical_domain"])]
    tau_blur_val: dict[str, float] = {}
    val_group_counts: dict[str, int] = {}
    for bg in ("NON_ACRAL_DERM_OR_PAIRED", "ACRAL_DERM", "CLINICAL"):
        vals = qc_val.loc[(qc_val["blur_group"] == bg) & (qc_val["sigma_roi_sq"].notna()), "sigma_roi_sq"].to_numpy()
        val_group_counts[bg] = int(len(vals))
        tau_blur_val[bg] = float(np.percentile(vals, 5.0)) if len(vals) >= 10 else 10.0

    print(f"      val-calibrated tau_blur (5th pct): { {k: round(v, 2) for k, v in tau_blur_val.items()} } counts={val_group_counts}", flush=True)

    # Apply val-calibrated gate to held-out test set (N=2,238)
    # Note: for rows that previously hit mask_area_ratio > 0.95, audit_medsam_qc_test stored sigma_roi_sq=NaN;
    # re-score sigma_roi_sq ONLY for those 309 rows using MedSAM so the val-calibrated gate is 100% exact!
    m["blur_group"] = [_blur_group(mo, dm) for mo, dm in zip(m["modality"], m["anatomical_domain"])]
    need_sigma = m["mask_area_ratio"] > 0.95
    if int(need_sigma.sum()) > 0:
        from backend.models.medsam_xai import segment_lesion_medsam
        from backend.models.qc_artifact_gate import compute_roi_blur_variance
        from segment_anything import sam_model_registry

        device = resolve_device()
        path_lookup = clean_df.set_index("lesion_uid")
        print(f"      Computing exact sigma_roi_sq on {int(need_sigma.sum())} close-up (>0.95) test images...", flush=True)
        medsam = sam_model_registry["vit_b"](checkpoint=str(WEIGHTS_DIR / "medsam_vit_b.pth"))
        medsam.to(device=device)
        medsam.eval()
        for idx in m.index[need_sigma]:
            uid = str(m.at[idx, "lesion_uid"])
            r_src = path_lookup.loc[uid]
            p_path = _primary_path(r_src)
            with Image.open(Path(p_path)) as im:
                rgb_im = im.convert("RGB")
                if max(rgb_im.size) > 512:
                    rgb_im.thumbnail((512, 512), resample=Image.Resampling.BILINEAR)
                rgb = np.asarray(rgb_im, dtype=np.uint8)
            mask, _ = segment_lesion_medsam(rgb, medsam)
            sig = compute_roi_blur_variance(rgb, mask)
            m.at[idx, "sigma_roi_sq"] = float(sig) if np.isfinite(sig) else 0.0
        del medsam
        if device.type == "mps":
            torch.mps.empty_cache()

    val_cal_flag = []
    for r in m.itertuples(index=False):
        if r.mask_area_ratio < 0.005:
            val_cal_flag.append("empty_or_tiny_mask")
        elif not np.isfinite(r.sigma_roi_sq) or float(r.sigma_roi_sq) < tau_blur_val[r.blur_group]:
            val_cal_flag.append("severe_roi_blur")
        else:
            val_cal_flag.append("pass")
    m["val_cal_flag"] = val_cal_flag
    m["val_cal_pass"] = m["val_cal_flag"] == "pass"

    def _sum_vcal(sub: pd.DataFrame) -> dict[str, Any]:
        n = int(len(sub))
        np_ = int(sub["val_cal_pass"].sum())
        return {
            "n": n,
            "n_pass": np_,
            "pass_rate": float(np_ / n) if n else None,
            "n_reject": n - np_,
            "rejection_rate": float((n - np_) / n) if n else None,
            "n_empty_or_tiny_mask": int((sub["val_cal_flag"] == "empty_or_tiny_mask").sum()),
            "n_severe_roi_blur": int((sub["val_cal_flag"] == "severe_roi_blur").sum()),
        }

    s13 = m[m["fst_stratum"] == "FST_I_III"]
    s46 = m[m["fst_stratum"] == "FST_IV_VI"]
    _, p_vcal_fisher = fisher_exact(
        [
            [int((~s13["val_cal_pass"]).sum()), int(s13["val_cal_pass"].sum())],
            [int((~s46["val_cal_pass"]).sum()), int(s46["val_cal_pass"].sum())],
        ],
        alternative="two-sided",
    )

    val_calibrated = {
        "n_val_images": int(len(qc_val)),
        "upper_area_cap_removed": True,
        "min_mask_area_ratio": 0.005,
        "tau_blur_5th_pct_by_group": tau_blur_val,
        "val_counts_by_group": val_group_counts,
        "OVERALL": _sum_vcal(m),
        "FST_I_III": _sum_vcal(s13),
        "FST_IV_VI": _sum_vcal(s46),
        "UNKNOWN_FST": _sum_vcal(m[m["fst_stratum"] == "UNKNOWN_FST"]),
        "ACRAL_GLABROUS": _sum_vcal(m[m["anatomical_domain"] == "ACRAL_GLABROUS"]),
        "BALD": _sum_vcal(m[m["source_dataset"] == "bald"]),
        "fst_parity_fisher_exact_p": float(p_vcal_fisher),
        "qc_pass": _qc_partition_metrics(m[m["val_cal_pass"]]),
        "qc_reject": _qc_partition_metrics(m[~m["val_cal_pass"]]),
    }
    print(
        f"      val-calibrated QC: ALL pass={100*val_calibrated['OVERALL']['pass_rate']:.2f}%, "
        f"I-III={100*val_calibrated['FST_I_III']['pass_rate']:.2f}%, "
        f"IV-VI={100*val_calibrated['FST_IV_VI']['pass_rate']:.2f}% (Fisher P={p_vcal_fisher:.4f}), "
        f"BALD={100*val_calibrated['BALD']['pass_rate']:.2f}%",
        flush=True,
    )
    return {"default_gate_end_to_end": default_end_to_end, "val_calibrated_gate": val_calibrated}


# ---------------------------------------------------------------------------
# Stage 3: 100% Symmetric N=120 Conformal VLM Comparison + DeLong + Ties
# ---------------------------------------------------------------------------
def _signed_vlm_score(payload: Arm2FrontierVLMPayload) -> float:
    c = float(payload.confidence_pct) / 100.0
    return c if payload.biopsy_recommended else (1.0 - c)


def audit_symmetric_vlm_and_stats() -> dict[str, Any]:
    print("[Stage 3/4] Symmetric N=120 CV+ DermFM-Zero, paired DeLong/bootstrap P, tie diagnostics...", flush=True)
    pool = json.loads((STUDY_CACHE_DIR / "master_pool.json").read_text(encoding="utf-8"))
    clean_df = pd.read_parquet(PROCESSED_DIR / "master_index_clean_eval.parquet")
    pid_lookup = clean_df.set_index("lesion_uid")["patient_uid"].astype(str).to_dict()

    rows = []
    for entry in pool:
        cid = str(entry["case_id"])
        cdir = STUDY_CACHE_DIR / cid
        fl = Arm2FrontierVLMPayload.model_validate_json((cdir / f"{StudyArm.ARM2_FRONTIER_VLM.value}.json").read_text())
        li = Arm2FrontierVLMPayload.model_validate_json((cdir / "ARM2_FLASH_LITE_SUPPLEMENTARY.json").read_text())
        a4 = AnalyzeResponse.model_validate_json((cdir / f"{StudyArm.ARM4_FULL_SYSTEM.value}.json").read_text())
        rows.append(
            {
                "case_id": cid,
                "lesion_uid": str(entry["lesion_uid"]),
                "patient_uid": pid_lookup.get(str(entry["lesion_uid"]), str(entry["lesion_uid"])),
                "y": int(entry["malignancy_binary"]),
                "fst_stratum": str(entry["fst_stratum"]),
                "anatomical_domain": str(entry["anatomical_domain"]),
                "p_dermfm": float(a4.p_mal),
                "s_flash": _signed_vlm_score(fl),
                "s_lite": _signed_vlm_score(li),
            }
        )
    rdf = pd.DataFrame(rows)

    def _q_exact(arr: np.ndarray, alpha: float) -> float:
        n = len(arr)
        if n == 0:
            return 1.0
        k = int(math.ceil((n + 1) * (1.0 - alpha)))
        if k > n:
            return 1.0
        return float(np.sort(arr)[k - 1])

    def _cvplus_sym(scores: np.ndarray, strata: Optional[np.ndarray] = None) -> dict[str, Any]:
        y = rdf["y"].to_numpy(dtype=np.int64)
        groups = rdf["patient_uid"].astype(str).to_numpy()
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        referred = np.zeros(len(y), dtype=np.int64)
        abstained = np.zeros(len(y), dtype=np.int64)
        for tr_idx, va_idx in sgkf.split(scores, y, groups):
            for i in va_idx:
                tr_sub = tr_idx[strata[tr_idx] == strata[i]] if strata is not None else tr_idx
                mal_s = 1.0 - scores[tr_sub][y[tr_sub] == 1]
                ben_s = scores[tr_sub][y[tr_sub] == 0]
                q1 = _q_exact(mal_s, 0.05)
                q0 = _q_exact(ben_s, 0.15)
                in_m = (1.0 - scores[i]) <= q1
                in_b = scores[i] <= q0
                referred[i] = 0 if (in_b and not in_m) else 1
                abstained[i] = 1 if (in_b == in_m) else 0

        def _sum(mask: np.ndarray) -> dict[str, Any]:
            yi, ri, ai = y[mask], referred[mask], abstained[mask]
            tp = int(np.sum((yi == 1) & (ri == 1)))
            fn = int(np.sum((yi == 1) & (ri == 0)))
            tn = int(np.sum((yi == 0) & (ri == 0)))
            fp = int(np.sum((yi == 0) & (ri == 1)))
            ab = int(np.sum(ai == 1))
            n = int(len(yi))
            return {
                "n": n, "tp": tp, "fn": fn, "tn": tn, "fp": fp, "abstention_count": ab,
                "sensitivity": float(tp / (tp + fn)) if (tp + fn) else None,
                "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
                "abstention_rate": float(ab / n) if n else None,
                "referral_burden": float((tp + fp) / n) if n else None,
            }

        return {
            "OVERALL": _sum(np.ones(len(y), dtype=bool)),
            "FST_IV_VI": _sum(rdf["fst_stratum"].to_numpy() == "FST_IV_VI"),
            "ACRAL_GLABROUS": _sum(rdf["anatomical_domain"].to_numpy() == "ACRAL_GLABROUS"),
        }

    strata_col = np.where(
        rdf["anatomical_domain"] == "ACRAL_GLABROUS",
        "ACRAL_GLABROUS",
        np.where(rdf["fst_stratum"] == "FST_IV_VI", "FST_IV_VI", "NON_ACRAL_OTHER"),
    )
    dz_cv_glob = _cvplus_sym(rdf["p_dermfm"].to_numpy(), strata=None)
    dz_cv_strat = _cvplus_sym(rdf["p_dermfm"].to_numpy(), strata=strata_col)

    # Paired DeLong + 1,000-resample paired patient-cluster bootstrap P-values
    paired_tests: dict[str, Any] = {}
    for ck, sub in [
        ("OVERALL", rdf),
        ("FST_IV_VI", rdf[rdf["fst_stratum"] == "FST_IV_VI"]),
        ("ACRAL_GLABROUS", rdf[rdf["anatomical_domain"] == "ACRAL_GLABROUS"]),
    ]:
        y = sub["y"].to_numpy(dtype=np.int64)
        sa = sub["p_dermfm"].to_numpy(dtype=np.float64)
        sb = sub["s_flash"].to_numpy(dtype=np.float64)
        pids = sub["patient_uid"].astype(str).to_numpy()
        dl = paired_delong_test(y, sa, sb)
        diffs = []
        for idx in _cluster_bootstrap_indices(pids, 1000, seed=42):
            if len(np.unique(y[idx])) == 2:
                diffs.append(float(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx])))
        d_arr = np.asarray(diffs, dtype=np.float64)
        p_boot = float(2.0 * min(np.mean(d_arr <= 0.0), np.mean(d_arr >= 0.0)))
        paired_tests[ck] = {
            "n": int(len(sub)),
            "auroc_dermfm_zero": dl["auroc_a"],
            "auroc_gemini_3_5_flash": dl["auroc_b"],
            "delta_auroc": dl["delta_auroc"],
            "delong_se": dl["se"],
            "delong_z": dl["z"],
            "delong_p_value": dl["p_value"],
            "bootstrap_delta_ci_low": float(np.percentile(d_arr, 2.5)),
            "bootstrap_delta_ci_high": float(np.percentile(d_arr, 97.5)),
            "bootstrap_two_sided_p": float(min(1.0, p_boot)),
        }

    # Score granularity & tie diagnostics
    gran: dict[str, Any] = {}
    for label, col in [("dermfm_zero", "p_dermfm"), ("gemini_3_5_flash", "s_flash"), ("gemini_3_5_flash_lite", "s_lite")]:
        arr = rdf[col].to_numpy(dtype=np.float64)
        vals, cnts = np.unique(np.round(arr, 6), return_counts=True)
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        gran[label] = {
            "n": int(len(arr)),
            "n_unique_scores": int(len(vals)),
            "largest_tie_group_size": int(np.max(cnts)),
            "largest_tie_score": float(vals[int(np.argmax(cnts))]),
            "frac_in_040_060": float(np.mean((arr >= 0.40) & (arr <= 0.60))),
            "frac_in_045_055": float(np.mean((arr >= 0.45) & (arr <= 0.55))),
            "n_in_045_055": int(np.sum((arr >= 0.45) & (arr <= 0.55))),
            "median": float(q50),
            "iqr": float(q75 - q25),
        }

    print(f"      Symmetric CV+ global DermFM: sens={100*dz_cv_glob['OVERALL']['sensitivity']:.1f}%, spec={100*dz_cv_glob['OVERALL']['specificity']:.1f}%, abst={100*dz_cv_glob['OVERALL']['abstention_rate']:.1f}%", flush=True)
    print(f"      Symmetric CV+ strat  DermFM: sens={100*dz_cv_strat['OVERALL']['sensitivity']:.1f}%, spec={100*dz_cv_strat['OVERALL']['specificity']:.1f}%, abst={100*dz_cv_strat['OVERALL']['abstention_rate']:.1f}%", flush=True)
    for ck, pt in paired_tests.items():
        print(f"      Paired AUROC {ck}: delta={pt['delta_auroc']:+.4f}, DeLong P={pt['delong_p_value']:.4f}, boot P={pt['bootstrap_two_sided_p']:.4f}", flush=True)
    print(f"      Granularity Flash: unique={gran['gemini_3_5_flash']['n_unique_scores']}, max_tie={gran['gemini_3_5_flash']['largest_tie_group_size']} @ {gran['gemini_3_5_flash']['largest_tie_score']}, in [0.45,0.55]={gran['gemini_3_5_flash']['n_in_045_055']}/120", flush=True)

    return {
        "conformal_wrapped_dermfm_zero_global_cvplus": dz_cv_glob,
        "conformal_wrapped_dermfm_zero_stratified_cvplus": dz_cv_strat,
        "paired_auroc_tests": paired_tests,
        "score_granularity_diagnostics": gran,
    }


# ---------------------------------------------------------------------------
# Stage 4: Quantitative RAG Clinical-Category Retrieval-Relevance Audit
# ---------------------------------------------------------------------------
GUIDELINE_FAMILY: dict[str, set[str]] = {
    "mel": {"aad-melanoma.pdf", "nccn-cutaneous-melanoma.pdf"},
    "bcc": {"aad-basal.pdf", "nccn-basal.pdf"},
    "sccka": {"aad-carcinoma.pdf", "nccn-squamous.pdf"},
    "akiec": {"aad-carcinoma.pdf", "nccn-squamous.pdf"},
}


def audit_rag_retrieval_relevance() -> dict[str, Any]:
    print("[Stage 4/4] Quantitative RAG clinical-category retrieval-relevance audit (120 cases)...", flush=True)
    pool = json.loads((STUDY_CACHE_DIR / "master_pool.json").read_text(encoding="utf-8"))
    clean_df = pd.read_parquet(PROCESSED_DIR / "master_index_clean_eval.parquet")
    dx_lookup = clean_df.set_index("lesion_uid")["dx_11class"].astype(str).to_dict()
    retriever = GuidelineRetriever()
    assert retriever._ensure_loaded(), "ChromaDB guideline store unavailable"

    records = []
    t0 = time.monotonic()
    for i, entry in enumerate(pool):
        cid = str(entry["case_id"])
        uid = str(entry["lesion_uid"])
        a4 = AnalyzeResponse.model_validate_json((STUDY_CACHE_DIR / cid / f"{StudyArm.ARM4_FULL_SYSTEM.value}.json").read_text())
        pred_dx = a4.predicted_11class.value if a4.predicted_11class is not None else "none"
        gt_dx = dx_lookup.get(uid, "nan")
        chunks = retriever.retrieve(a4, top_k=4)
        docs = [c.source_document for c in chunks]
        records.append(
            {
                "case_id": cid,
                "pred_dx": pred_dx,
                "gt_dx": gt_dx,
                "anatomical_domain": str(entry["anatomical_domain"]),
                "docs": docs,
            }
        )
        if (i + 1) % 30 == 0 or (i + 1) == len(pool):
            print(f"        Retrieved [{i + 1}/{len(pool)}] elapsed={time.monotonic() - t0:.1f}s", flush=True)

    def _score(subset: list[dict[str, Any]], key_field: str) -> dict[str, Any]:
        if not subset:
            return {"n": 0, "recall_at_4": None, "precision_at_4": None, "mrr_at_4": None}
        hits, precs, mrrs = [], [], []
        for rec in subset:
            fam = GUIDELINE_FAMILY[rec[key_field]]
            rel = [1 if d in fam else 0 for d in rec["docs"]]
            hits.append(1.0 if any(rel) else 0.0)
            precs.append(float(sum(rel) / max(1, len(rel))))
            rr = 0.0
            for rank, r_flag in enumerate(rel, start=1):
                if r_flag:
                    rr = 1.0 / rank
                    break
            mrrs.append(rr)
        return {
            "n": len(subset),
            "recall_at_4": float(np.mean(hits)),
            "n_hits": int(sum(hits)),
            "precision_at_4": float(np.mean(precs)),
            "mrr_at_4": float(np.mean(mrrs)),
        }

    q_elig = [r for r in records if r["pred_dx"] in GUIDELINE_FAMILY]
    gt_elig = [r for r in records if r["gt_dx"] in GUIDELINE_FAMILY]
    gt_miss_upstream = [r for r in gt_elig if GUIDELINE_FAMILY.get(r["pred_dx"], set()) != GUIDELINE_FAMILY[r["gt_dx"]] and not any(d in GUIDELINE_FAMILY[r["gt_dx"]] for d in r["docs"])]
    gt_miss_retriever = [r for r in gt_elig if GUIDELINE_FAMILY.get(r["pred_dx"], set()) == GUIDELINE_FAMILY[r["gt_dx"]] and not any(d in GUIDELINE_FAMILY[r["gt_dx"]] for d in r["docs"])]

    acral_mel = [r for r in records if r["gt_dx"] == "mel" and r["anatomical_domain"] == "ACRAL_GLABROUS"]
    out = {
        "n_cases_total": len(records),
        "guideline_family_map": {k: sorted(v) for k, v in GUIDELINE_FAMILY.items()},
        "query_to_guideline": {
            "OVERALL": _score(q_elig, "pred_dx"),
            "mel": _score([r for r in q_elig if r["pred_dx"] == "mel"], "pred_dx"),
            "bcc": _score([r for r in q_elig if r["pred_dx"] == "bcc"], "pred_dx"),
            "sccka_akiec": _score([r for r in q_elig if r["pred_dx"] in ("sccka", "akiec")], "pred_dx"),
        },
        "ground_truth_biopsy_to_guideline": {
            "OVERALL": _score(gt_elig, "gt_dx"),
            "mel": _score([r for r in gt_elig if r["gt_dx"] == "mel"], "gt_dx"),
            "bcc": _score([r for r in gt_elig if r["gt_dx"] == "bcc"], "gt_dx"),
            "sccka_akiec": _score([r for r in gt_elig if r["gt_dx"] in ("sccka", "akiec")], "gt_dx"),
            "acral_mel": _score(acral_mel, "gt_dx"),
            "misses_due_to_upstream_dx_mismatch": len(gt_miss_upstream),
            "misses_due_to_retriever_error": len(gt_miss_retriever),
        },
    }
    qo = out["query_to_guideline"]["OVERALL"]
    go = out["ground_truth_biopsy_to_guideline"]["OVERALL"]
    print(f"      Query->Guideline (n={qo['n']}): Recall@4={100*qo['recall_at_4']:.1f}%, Prec@4={100*qo['precision_at_4']:.1f}%, MRR@4={qo['mrr_at_4']:.3f}", flush=True)
    print(f"      GT->Guideline    (n={go['n']}): Recall@4={100*go['recall_at_4']:.1f}%, Prec@4={100*go['precision_at_4']:.1f}%, MRR@4={go['mrr_at_4']:.3f} (upstream={len(gt_miss_upstream)}, ret_err={len(gt_miss_retriever)})", flush=True)
    return out


def main() -> int:
    stats = json.loads(PAPER_STATS_PATH.read_text(encoding="utf-8"))

    monet_new = audit_and_retrain_monet_mlp(stats)
    stats["pipeline_module_audits"]["monet_artifact_mlp_retrained"] = monet_new

    medsam_new = audit_medsam_qc_end_to_end()
    stats["pipeline_module_audits"]["medsam_qc_gate_extended"] = medsam_new

    vlm_sym = audit_symmetric_vlm_and_stats()
    stats["vlm_fair_benchmark_120"].update(vlm_sym)

    rag_rel = audit_rag_retrieval_relevance()
    stats["rag_retrieval_relevance_audit"] = rag_rel

    PAPER_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== ALL FINAL SUBMISSION AUDITS SAVED TO paper_stats_verified.json ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
