from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader

from backend.core.dependencies import resolve_device
from backend.core.schemas import (
    AnalyzeResponse,
    AnatomicalDomain,
    Arm2FrontierVLMPayload,
    BackboneId,
    FSTStratum,
    Modality,
    StudyArm,
    TIER_B_LODO_DATASETS,
    TriageAction,
    build_conformal_stratum_key,
    derive_fst_stratum,
)
from backend.models.backbone_adapter import BackboneAdapter
from backend.models.dual_stream import DualViewFusionNet
from backend.services.conformal_referral import MondrianConformalCalibrator
from backend.services.study_store import partition_into_balanced_blocks
from scripts.run_paper_benchmarks import (
    _fit_conformal_calibrator,
    compute_ece,
    run_rag_faithfulness_audit,
)
from scripts.train_multiview import _build_row_targets, _prep_image_fast

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
WEIGHTS_DIR = PROJECT_ROOT / "data" / "weights"
STUDY_CACHE_DIR = PROJECT_ROOT / "data" / "study_cache"

DCA_THRESHOLDS_KEY: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)
DCA_THRESHOLDS_GRID: tuple[float, ...] = tuple(round(0.02 + 0.01 * i, 2) for i in range(29))
PARETO_ALPHAS: tuple[float, ...] = (0.05, 0.08, 0.10, 0.15)
BACKBONES: tuple[BackboneId, ...] = (
    BackboneId.DERMFM_ZERO,
    BackboneId.DERMLIP_PANDERM,
    BackboneId.DINOV2_VITB14,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _fit_calibration_slope_and_citl(
    y_true: np.ndarray, y_prob: np.ndarray
) -> tuple[Optional[float], Optional[float]]:
    """Globally optimal convex MLE logistic calibration slope (beta_1) and fixed-slope CITL."""
    from scipy.optimize import minimize

    y = np.asarray(y_true, dtype=np.float64)
    if len(y) < 4 or len(np.unique(y)) < 2:
        return None, None
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    lp = np.log(p / (1.0 - p))

    # CITL: unique MLE intercept with slope fixed at 1.0 (sum(sigmoid(a + lp)) = sum(y))
    def _nll_citl(params: np.ndarray) -> tuple[float, np.ndarray]:
        a = float(params[0])
        s = a + lp
        nll = float(np.sum(np.logaddexp(0.0, s) - y * s))
        grad = float(np.sum(_sigmoid(s) - y))
        return nll, np.array([grad], dtype=np.float64)

    res_citl = minimize(_nll_citl, np.array([0.0]), jac=True, method="BFGS")
    citl = float(res_citl.x[0]) if res_citl.success and np.isfinite(res_citl.x[0]) else None

    # Calibration slope: unique convex 2-parameter MLE (b0 + b1 * lp)
    def _nll_slope(params: np.ndarray) -> tuple[float, np.ndarray]:
        b0, b1 = float(params[0]), float(params[1])
        s = b0 + b1 * lp
        pred = _sigmoid(s)
        nll = float(np.sum(np.logaddexp(0.0, s) - y * s))
        diff = pred - y
        grad = np.array([np.sum(diff), np.sum(diff * lp)], dtype=np.float64)
        return nll, grad

    res_slope = minimize(_nll_slope, np.array([0.0, 1.0]), jac=True, method="BFGS")
    slope = float(res_slope.x[1]) if res_slope.success and np.isfinite(res_slope.x[1]) else None
    return slope, citl


def _oe_ratio(y_true: np.ndarray, y_prob: np.ndarray) -> Optional[float]:
    denom = float(np.sum(y_prob))
    if denom <= 1e-12:
        return None
    return float(np.sum(y_true) / denom)


def _dca_nb_binary(y_true: np.ndarray, preds: np.ndarray, pt: float) -> float:
    n = len(y_true)
    if n == 0 or pt >= 1.0:
        return 0.0
    tp = float(np.sum((preds == 1) & (y_true == 1)))
    fp = float(np.sum((preds == 1) & (y_true == 0)))
    return float((tp / n) - (fp / n) * (pt / (1.0 - pt)))


def _dca_treat_all(y_true: np.ndarray, pt: float) -> float:
    if len(y_true) == 0 or pt >= 1.0:
        return 0.0
    prev = float(np.mean(y_true))
    return float(prev - (1.0 - prev) * (pt / (1.0 - pt)))


def _ci_pair(vals: list[float]) -> dict[str, Optional[float]]:
    finite = [v for v in vals if v is not None and np.isfinite(v)]
    if not finite:
        return {"ci_low": None, "ci_high": None}
    return {
        "ci_low": float(np.percentile(finite, 2.5)),
        "ci_high": float(np.percentile(finite, 97.5)),
    }


def _cluster_bootstrap_indices(patient_uids: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(patient_uids, return_inverse=True)
    buckets = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    n_clusters = len(uniq)
    out: list[np.ndarray] = []
    for _ in range(n_boot):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        out.append(np.concatenate([buckets[c] for c in chosen]))
    return out


def _evaluate_cohort_with_cis(
    sub_df: pd.DataFrame,
    cal: MondrianConformalCalibrator,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    y = sub_df["malignancy_binary"].to_numpy(dtype=np.int64)
    p = sub_df["p_mal"].to_numpy(dtype=np.float64)
    pids = sub_df["patient_uid"].astype(str).to_numpy()
    n = int(len(sub_df))
    n_mal = int(np.sum(y == 1))
    n_ben = int(np.sum(y == 0))
    n_patients = int(len(np.unique(pids)))

    referred = np.zeros(n, dtype=np.int64)
    abstained = np.zeros(n, dtype=np.int64)
    for i, row in enumerate(sub_df.itertuples(index=False)):
        fst_v = row.fst_clinician
        fst = derive_fst_stratum(int(fst_v) if pd.notna(fst_v) else None)
        res = cal.predict(
            p_mal=float(row.p_mal),
            modality=Modality(str(row.modality)),
            anatomical_domain=AnatomicalDomain(str(row.anatomical_domain)),
            fst_stratum=fst,
        )
        referred[i] = 1 if res.triage_action != TriageAction.LOW_RISK_MONITOR else 0
        abstained[i] = (
            1 if res.triage_action == TriageAction.CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL else 0
        )

    tp = int(np.sum((y == 1) & (referred == 1)))
    fn = int(np.sum((y == 1) & (referred == 0)))
    tn = int(np.sum((y == 0) & (referred == 0)))
    fp = int(np.sum((y == 0) & (referred == 1)))
    abst_count = int(np.sum(abstained == 1))

    has_both = len(np.unique(y)) == 2
    auroc = float(roc_auc_score(y, p)) if has_both else None
    auprc = float(average_precision_score(y, p)) if has_both else None
    brier = float(brier_score_loss(y, p)) if n else None
    ece = float(compute_ece(y, p)) if n else None
    slope, citl = _fit_calibration_slope_and_citl(y, p)
    oe = _oe_ratio(y, p)
    sens = float(tp / n_mal) if n_mal else None
    spec = float(tn / n_ben) if n_ben else None
    abst_rate = float(abst_count / n) if n else None
    ref_rate = float((tp + fp) / n) if n else None

    boot_idx_list = _cluster_bootstrap_indices(pids, n_boot=n_boot, seed=seed)
    b_auroc: list[float] = []
    b_auprc: list[float] = []
    b_sens: list[float] = []
    b_spec: list[float] = []
    b_abst: list[float] = []
    b_ref: list[float] = []
    b_brier: list[float] = []
    b_ece: list[float] = []
    b_slope: list[float] = []
    b_citl: list[float] = []
    b_oe: list[float] = []

    for idx in boot_idx_list:
        yi, pi, ri, ai = y[idx], p[idx], referred[idx], abstained[idx]
        if len(np.unique(yi)) == 2:
            b_auroc.append(float(roc_auc_score(yi, pi)))
            b_auprc.append(float(average_precision_score(yi, pi)))
            s_i, c_i = _fit_calibration_slope_and_citl(yi, pi)
            if s_i is not None:
                b_slope.append(s_i)
            if c_i is not None:
                b_citl.append(c_i)
        n_m = int(np.sum(yi == 1))
        n_b = int(np.sum(yi == 0))
        if n_m > 0:
            b_sens.append(float(np.sum((yi == 1) & (ri == 1)) / n_m))
        if n_b > 0:
            b_spec.append(float(np.sum((yi == 0) & (ri == 0)) / n_b))
        b_abst.append(float(np.mean(ai)))
        b_ref.append(float(np.mean(ri)))
        b_brier.append(float(brier_score_loss(yi, pi)))
        b_ece.append(float(compute_ece(yi, pi)))
        oe_i = _oe_ratio(yi, pi)
        if oe_i is not None:
            b_oe.append(oe_i)

    dca_key: dict[str, dict[str, float]] = {}
    for pt in DCA_THRESHOLDS_KEY:
        dca_key[f"{pt:.2f}"] = {
            "arm4_conformal": _dca_nb_binary(y, referred, pt),
            "p_mal_threshold": _dca_nb_binary(y, (p >= pt).astype(np.int64), pt),
            "treat_all": _dca_treat_all(y, pt),
            "treat_none": 0.0,
        }

    dca_grid = {
        "thresholds": list(DCA_THRESHOLDS_GRID),
        "arm4_conformal": [_dca_nb_binary(y, referred, pt) for pt in DCA_THRESHOLDS_GRID],
        "p_mal_threshold": [_dca_nb_binary(y, (p >= pt).astype(np.int64), pt) for pt in DCA_THRESHOLDS_GRID],
        "treat_all": [_dca_treat_all(y, pt) for pt in DCA_THRESHOLDS_GRID],
        "treat_none": [0.0 for _ in DCA_THRESHOLDS_GRID],
    }

    return {
        "n_eval": n,
        "n_patients": n_patients,
        "n_malignant": n_mal,
        "n_benign": n_ben,
        "auroc": auroc,
        "auroc_ci_low": _ci_pair(b_auroc)["ci_low"],
        "auroc_ci_high": _ci_pair(b_auroc)["ci_high"],
        "auprc": auprc,
        "auprc_ci_low": _ci_pair(b_auprc)["ci_low"],
        "auprc_ci_high": _ci_pair(b_auprc)["ci_high"],
        "calibration": {
            "slope": slope,
            "slope_ci_low": _ci_pair(b_slope)["ci_low"],
            "slope_ci_high": _ci_pair(b_slope)["ci_high"],
            "citl": citl,
            "citl_ci_low": _ci_pair(b_citl)["ci_low"],
            "citl_ci_high": _ci_pair(b_citl)["ci_high"],
            "oe_ratio": oe,
            "oe_ratio_ci_low": _ci_pair(b_oe)["ci_low"],
            "oe_ratio_ci_high": _ci_pair(b_oe)["ci_high"],
            "brier": brier,
            "brier_ci_low": _ci_pair(b_brier)["ci_low"],
            "brier_ci_high": _ci_pair(b_brier)["ci_high"],
            "ece": ece,
            "ece_ci_low": _ci_pair(b_ece)["ci_low"],
            "ece_ci_high": _ci_pair(b_ece)["ci_high"],
        },
        "conformal_alpha_05": {
            "alpha_fn": 0.05,
            "alpha_fp": 0.15,
            "tp": tp,
            "fn": fn,
            "tn": tn,
            "fp": fp,
            "abstention_count": abst_count,
            "sensitivity": sens,
            "sensitivity_ci_low": _ci_pair(b_sens)["ci_low"],
            "sensitivity_ci_high": _ci_pair(b_sens)["ci_high"],
            "specificity": spec,
            "specificity_ci_low": _ci_pair(b_spec)["ci_low"],
            "specificity_ci_high": _ci_pair(b_spec)["ci_high"],
            "abstention_rate": abst_rate,
            "abstention_rate_ci_low": _ci_pair(b_abst)["ci_low"],
            "abstention_rate_ci_high": _ci_pair(b_abst)["ci_high"],
            "referral_burden": ref_rate,
            "referral_burden_ci_low": _ci_pair(b_ref)["ci_low"],
            "referral_burden_ci_high": _ci_pair(b_ref)["ci_high"],
        },
        "dca_key": dca_key,
        "dca_grid": dca_grid,
    }


def _fit_calibrator_for_alpha(df: pd.DataFrame, alpha_fn: float, alpha_fp: float = 0.15) -> MondrianConformalCalibrator:
    cal_df = df[(df["split"] == "cal") & (df["biopsy_proven"] == True)].copy()  # noqa: E712
    has_midas_cal = bool((cal_df["source_dataset"].astype(str).str.lower() == "mra_midas").any())
    fsts = [derive_fst_stratum(int(v) if pd.notna(v) else None) for v in cal_df["fst_clinician"]]
    cal = MondrianConformalCalibrator(
        alpha_fn=alpha_fn,
        alpha_fp=alpha_fp,
        fst_stratified_dermoscopy_enabled=has_midas_cal,
    )
    cal.fit(
        p_mal=cal_df["p_mal"].to_numpy(dtype=np.float64),
        y_mal=cal_df["malignancy_binary"].to_numpy(dtype=np.int64),
        modalities=[Modality(str(m)) for m in cal_df["modality"]],
        anatomical_domains=[AnatomicalDomain(str(d)) for d in cal_df["anatomical_domain"]],
        fst_strata=fsts,
    )
    tier_b_cal = cal_df[cal_df["source_dataset"].astype(str).str.lower().isin(TIER_B_LODO_DATASETS)].copy()
    if not tier_b_cal.empty:
        tb_fsts = [derive_fst_stratum(int(v) if pd.notna(v) else None) for v in tier_b_cal["fst_clinician"]]
        cal.fit_cross_conformal_cv_plus(
            p_mal=tier_b_cal["p_mal"].to_numpy(dtype=np.float64),
            y_mal=tier_b_cal["malignancy_binary"].to_numpy(dtype=np.int64),
            patient_uids=tier_b_cal["patient_uid"].astype(str).tolist(),
            modalities=[Modality(str(m)) for m in tier_b_cal["modality"]],
            anatomical_domains=[AnatomicalDomain(str(d)) for d in tier_b_cal["anatomical_domain"]],
            fst_strata=tb_fsts,
            only_underpowered_below=19,
        )
    return cal


def compute_dataset_accounting() -> dict[str, Any]:
    raw_df = pd.read_parquet(PROCESSED_DIR / "master_index.parquet")
    clean_df = pd.read_parquet(PROCESSED_DIR / "master_index_clean_eval.parquet")
    overlaps = json.loads((PROCESSED_DIR / "dermfm_pretraining_overlaps.json").read_text(encoding="utf-8"))

    def _summarize(df: pd.DataFrame) -> dict[str, Any]:
        fst_vals = [derive_fst_stratum(int(v) if pd.notna(v) else None).value for v in df["fst_clinician"]]
        splits = df["split"].value_counts().to_dict()
        in_scope_test = df[
            (df["split"] == "test")
            & (df["biopsy_proven"] == True)  # noqa: E712
            & (df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
        ]
        n = int(len(df))
        n_bp = int(df["biopsy_proven"].sum())
        n_mal = int(df["malignancy_binary"].sum())
        return {
            "n_lesions": n,
            "n_patients": int(df["patient_uid"].nunique()),
            "n_explicit_patient_id": int(df["has_explicit_patient_id"].sum()),
            "n_biopsy_proven": n_bp,
            "biopsy_proven_pct": float(100.0 * n_bp / n) if n else 0.0,
            "n_malignant": n_mal,
            "malignant_pct": float(100.0 * n_mal / n) if n else 0.0,
            "splits": {
                "train": int(splits.get("train", 0)),
                "val": int(splits.get("val", 0)),
                "cal": int(splits.get("cal", 0)),
                "test": int(splits.get("test", 0)),
                "unbiopsied_aux": int(splits.get("unbiopsied_aux", 0)),
                "test_in_scope": int(len(in_scope_test)),
                "test_in_scope_malignant": int(in_scope_test["malignancy_binary"].sum()),
            },
            "modalities": {
                "paired": int((df["modality"] == "paired").sum()),
                "dermoscopic": int((df["modality"] == "dermoscopic").sum()),
                "clinical": int((df["modality"] == "clinical").sum()),
            },
            "fst_strata": {
                "FST_I_III": int(sum(1 for f in fst_vals if f == "FST_I_III")),
                "FST_IV_VI": int(sum(1 for f in fst_vals if f == "FST_IV_VI")),
                "UNKNOWN_FST": int(sum(1 for f in fst_vals if f == "UNKNOWN_FST")),
            },
            "domains": {
                "NON_ACRAL_CUTANEOUS": int((df["anatomical_domain"] == "NON_ACRAL_CUTANEOUS").sum()),
                "ACRAL_GLABROUS": int((df["anatomical_domain"] == "ACRAL_GLABROUS").sum()),
                "OUT_OF_SCOPE_NAIL_MUCOSAL": int((df["anatomical_domain"] == "OUT_OF_SCOPE_NAIL_MUCOSAL").sum()),
            },
            "has_ruler_label_count": int(df["has_ruler_label"].sum()),
            "tier": "B_LODO_EXTERNAL" if str(df["source_dataset"].iloc[0]).lower() in TIER_B_LODO_DATASETS else "A_INTERNAL",
        }

    ds_order = ["milk10k", "bald", "derm7pt", "pad_ufes_20", "mra_midas", "ddi", "ddi2"]
    by_ds_raw = {ds: _summarize(raw_df[raw_df["source_dataset"] == ds]) for ds in ds_order}
    by_ds_clean = {ds: _summarize(clean_df[clean_df["source_dataset"] == ds]) for ds in ds_order}

    def _total(df: pd.DataFrame) -> dict[str, Any]:
        s = _summarize(df)
        s["tier"] = "ALL"
        return s

    # Verify master_pool.json composition & 3-block balance
    pool = json.loads((STUDY_CACHE_DIR / "master_pool.json").read_text(encoding="utf-8"))
    ds_lookup = clean_df.set_index("lesion_uid")["source_dataset"].to_dict()
    pool_rows = []
    for c in pool:
        pool_rows.append(
            {
                "case_id": c["case_id"],
                "lesion_uid": c["lesion_uid"],
                "source_dataset": str(ds_lookup.get(c["lesion_uid"], "unknown")),
                "modality": c["modality"],
                "anatomical_domain": c["anatomical_domain"],
                "fst_stratum": c["fst_stratum"],
                "malignancy_binary": int(c["malignancy_binary"]),
            }
        )
    pdf = pd.DataFrame(pool_rows)
    blocks = partition_into_balanced_blocks(pool, n_blocks=3)
    block_stats = []
    for b_idx, b in enumerate(blocks):
        bdf = pd.DataFrame(b)
        block_stats.append(
            {
                "block_id": b_idx,
                "n": int(len(bdf)),
                "n_malignant": int(bdf["malignancy_binary"].sum()),
                "n_benign": int((bdf["malignancy_binary"] == 0).sum()),
                "n_fst_iv_vi": int((bdf["fst_stratum"] == "FST_IV_VI").sum()),
                "n_fst_iv_vi_mal": int(((bdf["fst_stratum"] == "FST_IV_VI") & (bdf["malignancy_binary"] == 1)).sum()),
                "n_acral": int((bdf["anatomical_domain"] == "ACRAL_GLABROUS").sum()),
                "n_acral_mal": int(((bdf["anatomical_domain"] == "ACRAL_GLABROUS") & (bdf["malignancy_binary"] == 1)).sum()),
                "modalities": {k: int(v) for k, v in bdf["modality"].value_counts().to_dict().items()},
            }
        )

    return {
        "raw_total_rows": int(len(raw_df)),
        "clean_eval_total_rows": int(len(clean_df)),
        "pretraining_overlaps_removed": int(len(overlaps["flagged_eval_lesion_uids"])),
        "pretraining_overlap_uids": overlaps["flagged_eval_lesion_uids"],
        "overlap_stems_loaded": int(overlaps["overlap_stems_loaded"]),
        "oos_excluded_from_test": int(
            (
                (clean_df["split"] == "test")
                & (clean_df["biopsy_proven"] == True)  # noqa: E712
                & (clean_df["anatomical_domain"] == AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
            ).sum()
        ),
        "by_dataset_raw": by_ds_raw,
        "total_raw": _total(raw_df),
        "by_dataset_clean_eval": by_ds_clean,
        "total_clean_eval": _total(clean_df),
        "reader_study_pool_120": {
            "n_total": int(len(pdf)),
            "n_malignant": int(pdf["malignancy_binary"].sum()),
            "n_benign": int((pdf["malignancy_binary"] == 0).sum()),
            "by_dataset": {k: int(v) for k, v in pdf["source_dataset"].value_counts().to_dict().items()},
            "by_modality": {k: int(v) for k, v in pdf["modality"].value_counts().to_dict().items()},
            "by_fst_stratum": {k: int(v) for k, v in pdf["fst_stratum"].value_counts().to_dict().items()},
            "by_anatomical_domain": {k: int(v) for k, v in pdf["anatomical_domain"].value_counts().to_dict().items()},
            "blocks_3x40": block_stats,
        },
    }


def compute_vlm_head_to_head_audit() -> dict[str, Any]:
    pool = json.loads((STUDY_CACHE_DIR / "master_pool.json").read_text(encoding="utf-8"))
    clean_df = pd.read_parquet(PROCESSED_DIR / "master_index_clean_eval.parquet")
    pid_lookup = clean_df.set_index("lesion_uid")["patient_uid"].astype(str).to_dict()

    records: list[dict[str, Any]] = []
    for entry in pool:
        cid = str(entry["case_id"])
        cdir = STUDY_CACHE_DIR / cid
        flash = Arm2FrontierVLMPayload.model_validate_json(
            (cdir / f"{StudyArm.ARM2_FRONTIER_VLM.value}.json").read_text(encoding="utf-8")
        )
        lite = Arm2FrontierVLMPayload.model_validate_json(
            (cdir / "ARM2_FLASH_LITE_SUPPLEMENTARY.json").read_text(encoding="utf-8")
        )
        arm4 = AnalyzeResponse.model_validate_json(
            (cdir / f"{StudyArm.ARM4_FULL_SYSTEM.value}.json").read_text(encoding="utf-8")
        )
        assert flash.provider == "gemini" and flash.model_name == "gemini-3.5-flash"
        assert lite.provider == "gemini" and lite.model_name == "gemini-3.5-flash-lite"
        records.append(
            {
                "case_id": cid,
                "lesion_uid": str(entry["lesion_uid"]),
                "patient_uid": pid_lookup.get(str(entry["lesion_uid"]), str(entry["lesion_uid"])),
                "y": int(entry["malignancy_binary"]),
                "fst_stratum": str(entry["fst_stratum"]),
                "anatomical_domain": str(entry["anatomical_domain"]),
                "flash_pos": int(bool(flash.biopsy_recommended)),
                "lite_pos": int(bool(lite.biopsy_recommended)),
                "arm4_pos": int(arm4.triage_action != TriageAction.LOW_RISK_MONITOR),
                "arm4_action": arm4.triage_action.value,
                "p_mal": float(arm4.p_mal) if arm4.p_mal is not None else float("nan"),
            }
        )
    rdf = pd.DataFrame(records)

    def _mcnemar_exact(y_sub: np.ndarray, a_pos: np.ndarray, b_pos: np.ndarray, target_class: int) -> dict[str, Any]:
        mask = y_sub == target_class
        a = (a_pos[mask] == target_class).astype(int)
        b = (b_pos[mask] == target_class).astype(int)
        a_only = int(np.sum((a == 1) & (b == 0)))
        b_only = int(np.sum((a == 0) & (b == 1)))
        disc = a_only + b_only
        pval = float(binomtest(a_only, disc, 0.5).pvalue) if disc > 0 else 1.0
        return {"a_correct_b_wrong": a_only, "a_wrong_b_correct": b_only, "discordant": disc, "p_value": pval}

    def _summarize_subset(sub: pd.DataFrame) -> dict[str, Any]:
        y = sub["y"].to_numpy(dtype=np.int64)
        p = sub["p_mal"].to_numpy(dtype=np.float64)
        pids = sub["patient_uid"].astype(str).to_numpy()
        boot_idx = _cluster_bootstrap_indices(pids, n_boot=1000, seed=42)

        def _arm_stats(col: str, is_arm4: bool = False) -> dict[str, Any]:
            pred = sub[col].to_numpy(dtype=np.int64)
            tp = int(np.sum((y == 1) & (pred == 1)))
            fn = int(np.sum((y == 1) & (pred == 0)))
            tn = int(np.sum((y == 0) & (pred == 0)))
            fp = int(np.sum((y == 0) & (pred == 1)))
            n = int(len(sub))
            nm, nb = tp + fn, tn + fp
            bsens, bspec, bauroc = [], [], []
            for idx in boot_idx:
                yi, ri, pi = y[idx], pred[idx], p[idx]
                if np.sum(yi == 1) > 0:
                    bsens.append(float(np.sum((yi == 1) & (ri == 1)) / np.sum(yi == 1)))
                if np.sum(yi == 0) > 0:
                    bspec.append(float(np.sum((yi == 0) & (ri == 0)) / np.sum(yi == 0)))
                if is_arm4 and len(np.unique(yi)) == 2:
                    bauroc.append(float(roc_auc_score(yi, pi)))
            out: dict[str, Any] = {
                "n": n,
                "n_mal": nm,
                "n_ben": nb,
                "tp": tp,
                "fn": fn,
                "tn": tn,
                "fp": fp,
                "sensitivity": float(tp / nm) if nm else None,
                "sensitivity_ci_low": _ci_pair(bsens)["ci_low"],
                "sensitivity_ci_high": _ci_pair(bsens)["ci_high"],
                "specificity": float(tn / nb) if nb else None,
                "specificity_ci_low": _ci_pair(bspec)["ci_low"],
                "specificity_ci_high": _ci_pair(bspec)["ci_high"],
                "referral_rate": float((tp + fp) / n) if n else None,
            }
            if is_arm4:
                abst = int(np.sum(sub["arm4_action"] == TriageAction.CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL.value))
                out["abstention_count"] = abst
                out["abstention_rate"] = float(abst / n) if n else None
                out["p_mal_auroc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
                out["p_mal_auroc_ci_low"] = _ci_pair(bauroc)["ci_low"]
                out["p_mal_auroc_ci_high"] = _ci_pair(bauroc)["ci_high"]
            return out

        stacked = {}
        for lbl, mask in [("malignant", y == 1), ("benign", y == 0)]:
            actions = sub.loc[mask, "arm4_action"].value_counts().to_dict()
            stacked[lbl] = {
                "n": int(np.sum(mask)),
                "LOW_RISK_MONITOR": int(actions.get(TriageAction.LOW_RISK_MONITOR.value, 0)),
                "CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL": int(
                    actions.get(TriageAction.CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL.value, 0)
                ),
                "HIGH_RISK_BIOPSY_RECOMMENDED": int(
                    actions.get(TriageAction.HIGH_RISK_BIOPSY_RECOMMENDED.value, 0)
                ),
            }

        flash_pos = sub["flash_pos"].to_numpy(dtype=np.int64)
        lite_pos = sub["lite_pos"].to_numpy(dtype=np.int64)
        arm4_pos = sub["arm4_pos"].to_numpy(dtype=np.int64)

        dca_key = {
            f"{pt:.2f}": {
                "arm4_conformal": _dca_nb_binary(y, arm4_pos, pt),
                "gemini_3_5_flash": _dca_nb_binary(y, flash_pos, pt),
                "gemini_3_5_flash_lite": _dca_nb_binary(y, lite_pos, pt),
                "treat_all": _dca_treat_all(y, pt),
                "treat_none": 0.0,
            }
            for pt in DCA_THRESHOLDS_KEY
        }
        dca_grid = {
            "thresholds": list(DCA_THRESHOLDS_GRID),
            "arm4_conformal": [_dca_nb_binary(y, arm4_pos, pt) for pt in DCA_THRESHOLDS_GRID],
            "gemini_3_5_flash": [_dca_nb_binary(y, flash_pos, pt) for pt in DCA_THRESHOLDS_GRID],
            "gemini_3_5_flash_lite": [_dca_nb_binary(y, lite_pos, pt) for pt in DCA_THRESHOLDS_GRID],
            "treat_all": [_dca_treat_all(y, pt) for pt in DCA_THRESHOLDS_GRID],
            "treat_none": [0.0 for _ in DCA_THRESHOLDS_GRID],
        }

        return {
            "n": int(len(sub)),
            "n_mal": int(np.sum(y == 1)),
            "n_ben": int(np.sum(y == 0)),
            "arm2_flash": _arm_stats("flash_pos"),
            "arm2_flash_lite": _arm_stats("lite_pos"),
            "arm4_dermfm_zero": _arm_stats("arm4_pos", is_arm4=True),
            "mcnemar": {
                "arm4_vs_flash_sensitivity": _mcnemar_exact(y, arm4_pos, flash_pos, 1),
                "arm4_vs_flash_specificity": _mcnemar_exact(y, arm4_pos, flash_pos, 0),
                "arm4_vs_lite_sensitivity": _mcnemar_exact(y, arm4_pos, lite_pos, 1),
                "arm4_vs_lite_specificity": _mcnemar_exact(y, arm4_pos, lite_pos, 0),
            },
            "stacked_arm4_outcomes": stacked,
            "dca_key": dca_key,
            "dca_grid": dca_grid,
        }

    return {
        "n_pool": int(len(rdf)),
        "OVERALL": _summarize_subset(rdf),
        "FST_IV_VI": _summarize_subset(rdf[rdf["fst_stratum"] == "FST_IV_VI"]),
        "ACRAL_GLABROUS": _summarize_subset(rdf[rdf["anatomical_domain"] == "ACRAL_GLABROUS"]),
    }


def _forward_fusion_unmasked(
    fusion: DualViewFusionNet,
    derm_cls: torch.Tensor,
    clin_cls: torch.Tensor,
    modality_mask: torch.Tensor,
    age_norm: torch.Tensor,
    sex_id: torch.Tensor,
    site_id: torch.Tensor,
    domain_id: torch.Tensor,
) -> torch.Tensor:
    """Replicate pre-fix DualViewFusionNet where all 4 tabular tokens remained unmasked."""
    bs = modality_mask.shape[0]
    dev = modality_mask.device
    derm_tok = fusion.derm_proj(derm_cls).unsqueeze(1) + fusion.e_derm
    clin_tok = fusion.clin_proj(clin_cls).unsqueeze(1) + fusion.e_clin
    age_missing = torch.isnan(age_norm).float()
    age_clean = torch.nan_to_num(age_norm, nan=0.0).float()
    tok_age = fusion.age_tok(torch.stack([age_clean, age_missing], dim=-1)).unsqueeze(1)
    tok_sex = fusion.sex_emb(sex_id.long()).unsqueeze(1)
    tok_site = fusion.site_emb(site_id.long()).unsqueeze(1)
    tok_dom = fusion.domain_emb(domain_id.long()).unsqueeze(1)
    tokens = torch.cat([derm_tok, clin_tok, tok_age, tok_sex, tok_site, tok_dom], dim=1)
    tab_mask = torch.ones((bs, 4), dtype=modality_mask.dtype, device=dev)
    src_key_padding_mask = torch.cat([modality_mask.float(), tab_mask], dim=1) < 0.5
    encoded = fusion.encoder(tokens, src_key_padding_mask=src_key_padding_mask)
    active_weights = (~src_key_padding_mask).unsqueeze(-1).to(encoded.dtype)
    pooled = (encoded * active_weights).sum(dim=1) / active_weights.sum(dim=1).clamp_min(1.0)
    z_joint = F.normalize(pooled, p=2, dim=-1)
    logits_mal = fusion.head_mal(z_joint)
    return fusion.calibrated_malignancy_prob(logits_mal)


def run_missing_metadata_ablation() -> dict[str, Any]:
    pred_df = pd.read_parquet(PROCESSED_DIR / "predictions_dermfm_zero.parquet")
    test_df = pred_df[
        (pred_df["split"] == "test")
        & (pred_df["biopsy_proven"] == True)  # noqa: E712
        & (pred_df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
    ].copy()
    test_df["fst_stratum"] = [
        derive_fst_stratum(int(v) if pd.notna(v) else None).value for v in test_df["fst_clinician"]
    ]
    sub_mask = (
        test_df["source_dataset"].isin(["ddi", "ddi2"])
        | (test_df["fst_stratum"] == "FST_IV_VI")
    )
    sub_df = test_df[sub_mask].reset_index(drop=True)
    print(f"[Ablation A] Running read-only masked vs unmasked forward pass on {len(sub_df)} rows...", flush=True)

    device = resolve_device()
    print(f"[Ablation A] Device: {device}", flush=True)
    ckpt = torch.load(WEIGHTS_DIR / "v2_dermfm_zero.pt", map_location=device, weights_only=False)
    backbone = BackboneAdapter(BackboneId.DERMFM_ZERO, pretrained=True, image_size=224, device=device).eval()
    backbone.load_lora_state_dict(
        ckpt["backbone_lora_state_dict"],
        lora_r=int(ckpt.get("lora_r", 16)),
        lora_alpha=int(ckpt.get("lora_alpha", 32)),
        target_modules=list(ckpt.get("lora_target_modules", ["qkv", "proj"])),
    )
    backbone.eval()

    fusion = DualViewFusionNet(backbone_dim=backbone.embed_dim).to(device).eval()
    fusion.load_state_dict(ckpt["fusion_state_dict"], strict=True)
    with torch.no_grad():
        fusion.temperature.fill_(float(ckpt["temperature"]))

    # Extract embeddings identically to export_predictions.py / extract_or_load_frozen_features (_prep_image_fast)
    n_sub = len(sub_df)
    dim = int(backbone.embed_dim)
    derm_cls_all = torch.zeros((n_sub, dim), dtype=torch.float32)
    clin_cls_all = torch.zeros((n_sub, dim), dtype=torch.float32)
    has_derm_all = torch.zeros(n_sub, dtype=torch.float32)
    has_clin_all = torch.zeros(n_sub, dtype=torch.float32)

    def _is_valid_path(val: object) -> bool:
        return val is not None and not (isinstance(val, float) and np.isnan(val)) and bool(str(val).strip())

    def _encode_slot(col_name: str, out_t: torch.Tensor, flag_t: torch.Tensor) -> None:
        pairs = [(i, str(v)) for i, v in enumerate(sub_df[col_name].tolist()) if _is_valid_path(v)]
        with torch.no_grad():
            for start in range(0, len(pairs), 64):
                chunk = pairs[start : start + 64]
                x = torch.stack([_prep_image_fast(p, backbone.preprocess) for _, p in chunk], dim=0).to(device)
                cls_feat, _ = backbone.encode_image(x)
                cls_cpu = cls_feat.detach().cpu().float()
                for local_i, (row_i, _) in enumerate(chunk):
                    out_t[row_i] = cls_cpu[local_i]
                    flag_t[row_i] = 1.0

    _encode_slot("derm_image_path", derm_cls_all, has_derm_all)
    _encode_slot("clin_image_path", clin_cls_all, has_clin_all)

    p_masked_list: list[float] = []
    p_unmasked_list: list[float] = []
    with torch.no_grad():
        for start in range(0, n_sub, 64):
            end = min(start + 64, n_sub)
            rows_meta = [_build_row_targets(sub_df.iloc[i]) for i in range(start, end)]
            dc = derm_cls_all[start:end].to(device)
            cc = clin_cls_all[start:end].to(device)
            mod_mask = torch.stack([torch.tensor([has_derm_all[i], has_clin_all[i]]) for i in range(start, end)], dim=0).to(device)
            age_norm = torch.stack([m["age_norm"] for m in rows_meta]).to(device)
            sex_id = torch.stack([m["sex_id"] for m in rows_meta]).to(device)
            site_id = torch.stack([m["site_id"] for m in rows_meta]).to(device)
            domain_id = torch.stack([m["domain_id"] for m in rows_meta]).to(device)

            out_m = fusion(dc, cc, mod_mask, age_norm, sex_id, site_id, domain_id)
            pm = fusion.calibrated_malignancy_prob(out_m["logits_mal"]).cpu().numpy()
            pu = _forward_fusion_unmasked(
                fusion, dc, cc, mod_mask, age_norm, sex_id, site_id, domain_id
            ).cpu().numpy()
            p_masked_list.extend([float(v) for v in pm])
            p_unmasked_list.extend([float(v) for v in pu])

    p_parquet = sub_df["p_mal"].to_numpy(dtype=np.float64)
    p_masked = np.asarray(p_masked_list, dtype=np.float64)
    p_unmasked = np.asarray(p_unmasked_list, dtype=np.float64)
    max_diff = float(np.max(np.abs(p_masked - p_parquet)))
    print(f"[Ablation A] Parity check max|p_masked - p_parquet| = {max_diff:.6f}", flush=True)
    if max_diff >= 1e-3:
        raise RuntimeError(f"Masked ablation parity check failed: max_diff={max_diff:.6f} >= 1e-3")

    abl_df = sub_df[
        ["lesion_uid", "patient_uid", "source_dataset", "modality", "anatomical_domain", "fst_stratum", "malignancy_binary", "age", "sex", "anatomical_site"]
    ].copy()
    abl_df["p_mal_masked"] = p_masked
    abl_df["p_mal_unmasked"] = p_unmasked
    abl_df["p_mal_parquet"] = p_parquet
    abl_df.to_parquet(PROCESSED_DIR / "ablation_missing_metadata.parquet", index=False)

    def _dist_stats(arr: np.ndarray) -> dict[str, float]:
        return {
            "median": float(np.median(arr)),
            "q25": float(np.percentile(arr, 25)),
            "q75": float(np.percentile(arr, 75)),
            "mean": float(np.mean(arr)),
        }

    def _auroc_with_ci(frame: pd.DataFrame, col: str) -> dict[str, Optional[float]]:
        y = frame["malignancy_binary"].to_numpy(dtype=np.int64)
        p = frame[col].to_numpy(dtype=np.float64)
        pids = frame["patient_uid"].astype(str).to_numpy()
        val = float(roc_auc_score(y, p))
        boots = [
            float(roc_auc_score(y[idx], p[idx]))
            for idx in _cluster_bootstrap_indices(pids, n_boot=1000, seed=42)
            if len(np.unique(y[idx])) == 2
        ]
        return {"auroc": val, **_ci_pair(boots)}

    summary: dict[str, Any] = {
        "device_used": str(device),
        "n_union": int(len(abl_df)),
        "max_abs_diff_vs_parquet": max_diff,
        "cohorts": {},
    }
    for label, mask in [
        ("ddi", abl_df["source_dataset"] == "ddi"),
        ("ddi2", abl_df["source_dataset"] == "ddi2"),
        ("FST_IV_VI", abl_df["fst_stratum"] == "FST_IV_VI"),
    ]:
        f = abl_df[mask]
        y_f = f["malignancy_binary"].to_numpy(dtype=np.int64)
        pm_f = f["p_mal_masked"].to_numpy(dtype=np.float64)
        pu_f = f["p_mal_unmasked"].to_numpy(dtype=np.float64)
        am = _auroc_with_ci(f, "p_mal_masked")
        au = _auroc_with_ci(f, "p_mal_unmasked")
        summary["cohorts"][label] = {
            "n": int(len(f)),
            "n_patients": int(f["patient_uid"].nunique()),
            "n_malignant": int(np.sum(y_f == 1)),
            "n_benign": int(np.sum(y_f == 0)),
            "pct_age_missing": float(100.0 * f["age"].isna().mean()),
            "pct_sex_unknown": float(100.0 * (f["sex"] == "unknown").mean()),
            "pct_site_other": float(100.0 * (f["anatomical_site"] == "other_cutaneous").mean()),
            "masked_p_mal_all": _dist_stats(pm_f),
            "unmasked_p_mal_all": _dist_stats(pu_f),
            "masked_p_mal_malignant": _dist_stats(pm_f[y_f == 1]),
            "unmasked_p_mal_malignant": _dist_stats(pu_f[y_f == 1]),
            "masked_p_mal_benign": _dist_stats(pm_f[y_f == 0]),
            "unmasked_p_mal_benign": _dist_stats(pu_f[y_f == 0]),
            "masked_auroc": am,
            "unmasked_auroc": au,
            "delta_auroc": float(am["auroc"] - au["auroc"]),
        }
    return summary


def compute_vovk_ablation() -> dict[str, Any]:
    df = pd.read_parquet(PROCESSED_DIR / "predictions_dermfm_zero.parquet")
    df = df[(df["biopsy_proven"] == True) & (df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)].copy()  # noqa: E712
    df["stratum"] = [
        build_conformal_stratum_key(
            Modality(str(m)),
            AnatomicalDomain(str(d)),
            derive_fst_stratum(int(f) if pd.notna(f) else None),
            fst_stratified_dermoscopy_enabled=True,
        )
        for m, d, f in zip(df["modality"], df["anatomical_domain"], df["fst_clinician"])
    ]
    cal = df[df["split"] == "cal"]
    test = df[df["split"] == "test"]

    def _eval_pair(c_sub: pd.DataFrame, t_sub: pd.DataFrame, alpha_fn: float, alpha_fp: float = 0.15) -> dict[str, Any]:
        ms = np.sort(1.0 - c_sub[c_sub["malignancy_binary"] == 1]["p_mal"].to_numpy(dtype=np.float64))
        bs = np.sort(c_sub[c_sub["malignancy_binary"] == 0]["p_mal"].to_numpy(dtype=np.float64))
        n1, n0 = len(ms), len(bs)
        k1 = int(math.ceil((n1 + 1) * (1.0 - alpha_fn)))
        k0 = int(math.ceil((n0 + 1) * (1.0 - alpha_fp)))
        q1_ex = float(ms[k1 - 1]) if (n1 > 0 and k1 <= n1) else 1.0
        q1_bg = float(np.quantile(ms, k1 / n1, method="higher")) if (n1 > 0 and k1 <= n1) else 1.0
        q0_ex = float(bs[k0 - 1]) if (n0 > 0 and k0 <= n0) else 1.0
        q0_bg = float(np.quantile(bs, k0 / n0, method="higher")) if (n0 > 0 and k0 <= n0) else 1.0
        pt = t_sub["p_mal"].to_numpy(dtype=np.float64)
        yt = t_sub["malignancy_binary"].to_numpy(dtype=np.int64)

        def _stats(q1: float, q0: float) -> dict[str, Any]:
            im = (1.0 - pt) <= q1
            ib = pt <= q0
            lr = ib & (~im)
            tp = int(np.sum((~lr) & (yt == 1)))
            fn = int(np.sum(lr & (yt == 1)))
            tn = int(np.sum(lr & (yt == 0)))
            fp = int(np.sum((~lr) & (yt == 0)))
            abst = int(np.sum(im & ib))
            return {
                "q_hat_malignant": q1,
                "q_hat_benign": q0,
                "tp": tp,
                "fn": fn,
                "tn": tn,
                "fp": fp,
                "abstention_count": abst,
                "sensitivity": float(tp / (tp + fn)) if (tp + fn) else None,
                "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
                "abstention_rate": float(abst / len(yt)) if len(yt) else None,
            }

        return {
            "n_cal_malignant": n1,
            "n_cal_benign": n0,
            "k_malignant": k1,
            "k_benign": k0,
            "exact_Sk": _stats(q1_ex, q0_ex),
            "shifted_Sk1": _stats(q1_bg, q0_bg),
        }

    overall_ex = {"tp": 0, "fn": 0, "tn": 0, "fp": 0, "abst": 0}
    overall_bg = {"tp": 0, "fn": 0, "tn": 0, "fp": 0, "abst": 0}
    by_stratum_05: dict[str, Any] = {}
    for st in sorted(cal["stratum"].unique()):
        c_sub = cal[cal["stratum"] == st]
        t_sub = test[test["stratum"] == st]
        if t_sub.empty:
            continue
        res = _eval_pair(c_sub, t_sub, 0.05)
        by_stratum_05[st] = res
        for d_acc, key in [(overall_ex, "exact_Sk"), (overall_bg, "shifted_Sk1")]:
            for f in ("tp", "fn", "tn", "fp"):
                d_acc[f] += res[key][f]
            d_acc["abst"] += res[key]["abstention_count"]

    def _agg(acc: dict[str, int]) -> dict[str, Any]:
        tot = acc["tp"] + acc["fn"] + acc["tn"] + acc["fp"]
        return {
            **acc,
            "sensitivity": float(acc["tp"] / (acc["tp"] + acc["fn"])),
            "specificity": float(acc["tn"] / (acc["tn"] + acc["fp"])),
            "abstention_rate": float(acc["abst"] / tot),
        }

    bald_c = cal[cal["stratum"] == "DERMOSCOPIC|ACRAL_GLABROUS"]
    bald_t = test[test["stratum"] == "DERMOSCOPIC|ACRAL_GLABROUS"]
    bald_sweep = {f"{a:.2f}": _eval_pair(bald_c, bald_t, a) for a in PARETO_ALPHAS}

    return {
        "alpha_fn_05_overall": {
            "exact_Sk": _agg(overall_ex),
            "shifted_Sk1": _agg(overall_bg),
            "delta_tn": overall_ex["tn"] - overall_bg["tn"],
            "delta_abstention": overall_ex["abst"] - overall_bg["abst"],
            "delta_specificity_pp": 100.0 * (_agg(overall_ex)["specificity"] - _agg(overall_bg)["specificity"]),
        },
        "alpha_fn_05_by_stratum": by_stratum_05,
        "bald_acral_sweep": bald_sweep,
    }


def compute_lora_vs_frozen_ablation() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for b in ["dermfm_zero", "dinov2_vitb14"]:
        frozen = json.loads((PROCESSED_DIR / f"tripod_benchmarks_frozen_{b}.json").read_text(encoding="utf-8"))
        lora = json.loads((PROCESSED_DIR / f"tripod_benchmarks_{b}.json").read_text(encoding="utf-8"))
        out[b] = {}
        for lbl, f_obj, l_obj in [
            ("OVERALL", frozen["overall"], lora["overall"]),
            ("FST_IV_VI", frozen["by_fst_stratum"]["FST_IV_VI"], lora["by_fst_stratum"]["FST_IV_VI"]),
            ("ACRAL_GLABROUS", frozen["by_anatomical_domain"]["ACRAL_GLABROUS"], lora["by_anatomical_domain"]["ACRAL_GLABROUS"]),
            ("ddi", frozen["by_dataset"]["ddi"], lora["by_dataset"]["ddi"]),
            ("ddi2", frozen["by_dataset"]["ddi2"], lora["by_dataset"]["ddi2"]),
            ("bald", frozen["by_dataset"]["bald"], lora["by_dataset"]["bald"]),
            ("mra_midas", frozen["by_dataset"]["mra_midas"], lora["by_dataset"]["mra_midas"]),
        ]:
            out[b][lbl] = {
                "frozen_auroc": float(f_obj["auroc"]),
                "lora_auroc": float(l_obj["auroc"]),
                "delta_auroc": float(l_obj["auroc"] - f_obj["auroc"]),
                "frozen_ece": float(f_obj["ece"]),
                "lora_ece": float(l_obj["ece"]),
            }
    return out


def main() -> int:
    print("[1/6] Running full 120-case RAG faithfulness audit...", flush=True)
    rag_audit = run_rag_faithfulness_audit(STUDY_CACHE_DIR, max_cases=120)
    (PROCESSED_DIR / "rag_faithfulness_audit.json").write_text(
        json.dumps(rag_audit, indent=2), encoding="utf-8"
    )
    print(f"      RAG audit saved: {rag_audit}", flush=True)

    print("[2/6] Computing exact dataset & split accounting...", flush=True)
    dataset_accounting = compute_dataset_accounting()

    print("[3/6] Computing 1,000-resample cluster-bootstrap CIs, calibration & DCA across 3 backbones...", flush=True)
    backbones_report: dict[str, Any] = {}
    pareto_report: dict[str, Any] = {}
    for b in BACKBONES:
        print(f"      Backbone: {b.value}", flush=True)
        df = pd.read_parquet(PROCESSED_DIR / f"predictions_{b.value}.parquet")
        cal = _fit_conformal_calibrator(df)
        assert cal is not None
        test_df = df[
            (df["split"] == "test")
            & (df["biopsy_proven"] == True)  # noqa: E712
            & (df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
        ].copy()
        test_df["fst_stratum"] = [
            derive_fst_stratum(int(v) if pd.notna(v) else None).value for v in test_df["fst_clinician"]
        ]

        b_entry: dict[str, Any] = {
            "overall": _evaluate_cohort_with_cis(test_df, cal, n_boot=1000, seed=42),
            "by_fst_stratum": {
                k: _evaluate_cohort_with_cis(test_df[test_df["fst_stratum"] == k], cal, n_boot=1000, seed=42)
                for k in ("FST_IV_VI", "FST_I_III", "UNKNOWN_FST")
            },
            "by_anatomical_domain": {
                k: _evaluate_cohort_with_cis(test_df[test_df["anatomical_domain"] == k], cal, n_boot=1000, seed=42)
                for k in ("ACRAL_GLABROUS", "NON_ACRAL_CUTANEOUS")
            },
            "by_modality": {
                k: _evaluate_cohort_with_cis(test_df[test_df["modality"] == k], cal, n_boot=1000, seed=42)
                for k in ("paired", "dermoscopic", "clinical")
            },
            "by_dataset": {
                ds: _evaluate_cohort_with_cis(test_df[test_df["source_dataset"] == ds], cal, n_boot=1000, seed=42)
                for ds in ("milk10k", "bald", "derm7pt", "pad_ufes_20", "mra_midas", "ddi", "ddi2")
            },
        }
        backbones_report[b.value] = b_entry

        # Pareto sweep at alpha_fn in [0.05, 0.08, 0.10, 0.15] for OVERALL, FST_IV_VI, ACRAL_GLABROUS
        p_b: dict[str, Any] = {}
        for a_fn in PARETO_ALPHAS:
            cal_a = _fit_calibrator_for_alpha(df, alpha_fn=a_fn, alpha_fp=0.15)
            p_b[f"{a_fn:.2f}"] = {
                "OVERALL": _evaluate_cohort_with_cis(test_df, cal_a, n_boot=1000, seed=42)["conformal_alpha_05"],
                "FST_IV_VI": _evaluate_cohort_with_cis(
                    test_df[test_df["fst_stratum"] == "FST_IV_VI"], cal_a, n_boot=1000, seed=42
                )["conformal_alpha_05"],
                "ACRAL_GLABROUS": _evaluate_cohort_with_cis(
                    test_df[test_df["anatomical_domain"] == "ACRAL_GLABROUS"], cal_a, n_boot=1000, seed=42
                )["conformal_alpha_05"],
            }
            for grp in p_b[f"{a_fn:.2f}"].values():
                grp["alpha_fn"] = a_fn
        pareto_report[b.value] = p_b

    print("[4/6] Computing N=120 VLM head-to-head audit (McNemar + DCA + stacked outcomes)...", flush=True)
    vlm_h2h = compute_vlm_head_to_head_audit()

    print("[5/6] Computing ablations (missing-metadata masking, Vovk S_(k), LoRA vs frozen)...", flush=True)
    ablation_missing = run_missing_metadata_ablation()
    ablation_vovk = compute_vovk_ablation()
    ablation_lora = compute_lora_vs_frozen_ablation()

    print("[6/6] Collecting conformal quantiles & retrieval cutoffs metadata...", flush=True)
    conformal_quantiles = json.loads((PROCESSED_DIR / "conformal_quantiles.json").read_text(encoding="utf-8"))
    retrieval_cutoffs = json.loads((PROCESSED_DIR / "retrieval_cutoffs.json").read_text(encoding="utf-8"))

    # Read checkpoint metadata (read-only)
    ckpt_meta = {}
    for b in BACKBONES:
        ck = torch.load(WEIGHTS_DIR / f"v2_{b.value}.pt", map_location="cpu", weights_only=False)
        ckpt_meta[b.value] = {
            "backbone_dim": int(ck["backbone_dim"]),
            "temperature": float(ck["temperature"]),
            "lora_enabled": bool(ck.get("lora_enabled", False)),
            "lora_r": int(ck.get("lora_r", 0)),
            "lora_alpha": int(ck.get("lora_alpha", 0)),
            "lora_target_modules": list(ck.get("lora_target_modules", [])),
            "ruler_head_trained": bool(ck.get("ruler_head_trained", False)),
        }

    verified = {
        "schema_version": "1.0",
        "bootstrap_resamples": 1000,
        "bootstrap_type": "patient_cluster",
        "bootstrap_seed": 42,
        "rag_faithfulness_audit_120": rag_audit,
        "dataset_accounting": dataset_accounting,
        "checkpoint_metadata": ckpt_meta,
        "retrieval_cutoffs": retrieval_cutoffs,
        "conformal_quantiles_dermfm_zero": conformal_quantiles,
        "backbones": backbones_report,
        "pareto_sweep_alpha_fn": pareto_report,
        "vlm_head_to_head_120": vlm_h2h,
        "ablations": {
            "missing_metadata_masking": ablation_missing,
            "vovk_exact_order_statistic": ablation_vovk,
            "lora_vs_frozen": ablation_lora,
        },
    }

    out_path = PROCESSED_DIR / "paper_stats_verified.json"
    out_path.write_text(json.dumps(verified, indent=2), encoding="utf-8")
    print(f"Saved verified TRIPOD+AI audit -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
