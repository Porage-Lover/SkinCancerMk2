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
from scipy.stats import binomtest, fisher_exact, pearsonr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold

from backend.core.dependencies import resolve_device
from backend.core.schemas import (
    AnalyzeResponse,
    AnatomicalDomain,
    Arm2FrontierVLMPayload,
    BackboneId,
    FSTStratum,
    Modality,
    QCStatus,
    RetrievalSupportStatus,
    StudyArm,
    TIER_B_LODO_DATASETS,
    TriageAction,
    derive_fst_stratum,
)
from backend.models.backbone_adapter import BackboneAdapter
from backend.models.concept_head import BRAAFF_SPEC, ConceptRouter, DERM7PT_NAMES
from backend.models.qc_artifact_gate import (
    MONET_ARTIFACT_NAMES,
    QCArtifactMLP,
    evaluate_qc_gate,
    modality_to_onehot,
)
from backend.services.conformal_referral import MondrianConformalCalibrator
from backend.services.phenotype_retrieval import PhenotypeRetriever
from scripts.compute_paper_stats import _ci_pair, _cluster_bootstrap_indices
from scripts.precompute_study_cache import FRONTIER_VLM_SYSTEM_PROMPT
from scripts.train_multiview import _prep_image_fast

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
WEIGHTS_DIR = PROJECT_ROOT / "data" / "weights"
STUDY_CACHE_DIR = PROJECT_ROOT / "data" / "study_cache"
EVIDENCE_BANK_DIR = PROJECT_ROOT / "data" / "evidence_bank"
PAPER_STATS_PATH = PROCESSED_DIR / "paper_stats_verified.json"


def _eval_conformal_metrics(
    sub_df: pd.DataFrame, cal: MondrianConformalCalibrator
) -> dict[str, Any]:
    n = len(sub_df)
    if n == 0:
        return {"n": 0, "n_mal": 0, "n_ben": 0, "fn": 0, "tn": 0, "sensitivity": None, "specificity": None, "abstention_rate": None, "referral_burden": None}
    tp = fn = tn = fp = abst = 0
    for row in sub_df.itertuples(index=False):
        fst = derive_fst_stratum(int(row.fst_clinician) if pd.notna(row.fst_clinician) else None)
        res = cal.predict(
            p_mal=float(row.p_mal),
            modality=Modality(str(row.modality)),
            anatomical_domain=AnatomicalDomain(str(row.anatomical_domain)),
            fst_stratum=fst,
        )
        y = int(row.malignancy_binary)
        referred = res.triage_action != TriageAction.LOW_RISK_MONITOR
        if res.triage_action == TriageAction.CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL:
            abst += 1
        if y == 1:
            if referred:
                tp += 1
            else:
                fn += 1
        else:
            if referred:
                fp += 1
            else:
                tn += 1
    n_mal = tp + fn
    n_ben = tn + fp
    return {
        "n": int(n),
        "n_mal": int(n_mal),
        "n_ben": int(n_ben),
        "tp": int(tp),
        "fn": int(fn),
        "tn": int(tn),
        "fp": int(fp),
        "abstention_count": int(abst),
        "sensitivity": float(tp / n_mal) if n_mal else None,
        "specificity": float(tn / n_ben) if n_ben else None,
        "abstention_rate": float(abst / n),
        "referral_burden": float((tp + fp) / n),
    }


def _fit_cal_combined(cal_df: pd.DataFrame, fst_derm: bool) -> MondrianConformalCalibrator:
    cal = MondrianConformalCalibrator(
        alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=fst_derm
    )
    fsts = [derive_fst_stratum(int(v) if pd.notna(v) else None) for v in cal_df["fst_clinician"]]
    cal.fit(
        p_mal=cal_df["p_mal"].to_numpy(dtype=np.float64),
        y_mal=cal_df["malignancy_binary"].to_numpy(dtype=np.int64),
        modalities=[Modality(str(m)) for m in cal_df["modality"]],
        anatomical_domains=[AnatomicalDomain(str(d)) for d in cal_df["anatomical_domain"]],
        fst_strata=fsts,
    )
    tb = cal_df[cal_df["source_dataset"].astype(str).str.lower().isin(TIER_B_LODO_DATASETS)]
    if not tb.empty and fst_derm:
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


def audit_zero_shot_and_site_adaptation() -> dict[str, Any]:
    print("[Audit 1/5] Zero-shot conformal transfer vs low-shot site-adaptation curve...", flush=True)
    df = pd.read_parquet(PROCESSED_DIR / "predictions_dermfm_zero.parquet")
    df = df[
        (df["biopsy_proven"] == True)  # noqa: E712
        & (df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
    ].copy()
    df["fst_stratum"] = [
        derive_fst_stratum(int(v) if pd.notna(v) else None).value for v in df["fst_clinician"]
    ]
    tier_a_cal = df[
        (~df["source_dataset"].str.lower().isin(TIER_B_LODO_DATASETS)) & (df["split"] == "cal")
    ].copy()
    tier_b_all = df[df["source_dataset"].str.lower().isin(TIER_B_LODO_DATASETS)].copy()

    # 1. True zero-shot conformal transfer: fit STRICTLY on Tier A cal (fst_derm=False)
    cal_zs = _fit_cal_combined(tier_a_cal, fst_derm=False)
    zs_results = {
        "TIER_B_POOLED": _eval_conformal_metrics(tier_b_all, cal_zs),
        "FST_IV_VI": _eval_conformal_metrics(tier_b_all[tier_b_all["fst_stratum"] == "FST_IV_VI"], cal_zs),
        "MRA_MIDAS": _eval_conformal_metrics(tier_b_all[tier_b_all["source_dataset"] == "mra_midas"], cal_zs),
        "DDI": _eval_conformal_metrics(tier_b_all[tier_b_all["source_dataset"] == "ddi"], cal_zs),
        "DDI2": _eval_conformal_metrics(tier_b_all[tier_b_all["source_dataset"] == "ddi2"], cal_zs),
        "n_tier_a_cal": int(len(tier_a_cal)),
    }

    # 2. Low-shot site-adaptation curve (n_cal = 0, 25, 50, 100, 200, 50%) x 20 patient-grouped draws
    rng = np.random.default_rng(42)
    tb_patients = tier_b_all["patient_uid"].astype(str).unique().tolist()
    pat_to_rows: dict[str, list[int]] = {}
    for pos, pid in enumerate(tier_b_all["patient_uid"].astype(str).tolist()):
        pat_to_rows.setdefault(pid, []).append(pos)

    tb_by_ds_pats = {
        ds: tier_b_all.loc[tier_b_all["source_dataset"] == ds, "patient_uid"].astype(str).unique().tolist()
        for ds in ("mra_midas", "ddi", "ddi2")
    }

    curve: dict[str, Any] = {}
    for label, target_n in [("0", 0), ("25", 25), ("50", 50), ("100", 100), ("200", 200), ("50pct", -1)]:
        if target_n == 0:
            curve[label] = {
                "target_n_cal": 0,
                "mean_actual_n_cal": 0.0,
                "n_draws": 1,
                "cohorts": {
                    ck: {
                        "sensitivity_mean": zs_results[ck]["sensitivity"],
                        "sensitivity_sd": 0.0,
                        "specificity_mean": zs_results[ck]["specificity"],
                        "specificity_sd": 0.0,
                        "abstention_mean": zs_results[ck]["abstention_rate"],
                        "abstention_sd": 0.0,
                        "referral_mean": zs_results[ck]["referral_burden"],
                        "referral_sd": 0.0,
                    }
                    for ck in ("TIER_B_POOLED", "FST_IV_VI", "MRA_MIDAS", "DDI", "DDI2")
                },
            }
            continue

        draws_by_cohort: dict[str, dict[str, list[float]]] = {
            ck: {"sensitivity": [], "specificity": [], "abstention": [], "referral": []}
            for ck in ("TIER_B_POOLED", "FST_IV_VI", "MRA_MIDAS", "DDI", "DDI2")
        }
        actual_ns: list[int] = []
        for _ in range(20):
            chosen_pats: set[str] = set()
            if target_n == -1:
                for ds_pats in tb_by_ds_pats.values():
                    perm = list(ds_pats)
                    rng.shuffle(perm)
                    k_half = max(1, len(perm) // 2)
                    chosen_pats.update(perm[:k_half])
            else:
                perm = list(tb_patients)
                rng.shuffle(perm)
                count = 0
                for pid in perm:
                    chosen_pats.add(pid)
                    count += len(pat_to_rows[pid])
                    if count >= target_n:
                        break
            tb_cal = tier_b_all[tier_b_all["patient_uid"].astype(str).isin(chosen_pats)]
            tb_eval = tier_b_all[~tier_b_all["patient_uid"].astype(str).isin(chosen_pats)]
            actual_ns.append(int(len(tb_cal)))
            cal_adapt = _fit_cal_combined(pd.concat([tier_a_cal, tb_cal], ignore_index=True), fst_derm=True)
            for ck, sub_ev in [
                ("TIER_B_POOLED", tb_eval),
                ("FST_IV_VI", tb_eval[tb_eval["fst_stratum"] == "FST_IV_VI"]),
                ("MRA_MIDAS", tb_eval[tb_eval["source_dataset"] == "mra_midas"]),
                ("DDI", tb_eval[tb_eval["source_dataset"] == "ddi"]),
                ("DDI2", tb_eval[tb_eval["source_dataset"] == "ddi2"]),
            ]:
                m = _eval_conformal_metrics(sub_ev, cal_adapt)
                if m["sensitivity"] is not None:
                    draws_by_cohort[ck]["sensitivity"].append(m["sensitivity"])
                if m["specificity"] is not None:
                    draws_by_cohort[ck]["specificity"].append(m["specificity"])
                if m["abstention_rate"] is not None:
                    draws_by_cohort[ck]["abstention"].append(m["abstention_rate"])
                if m["referral_burden"] is not None:
                    draws_by_cohort[ck]["referral"].append(m["referral_burden"])

        def _ms(arr: list[float]) -> tuple[float, float]:
            a = np.asarray(arr, dtype=np.float64)
            return float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else 0.0

        curve[label] = {
            "target_n_cal": target_n if target_n > 0 else "50%_per_dataset",
            "mean_actual_n_cal": float(np.mean(actual_ns)),
            "n_draws": 20,
            "cohorts": {
                ck: {
                    "sensitivity_mean": _ms(v["sensitivity"])[0],
                    "sensitivity_sd": _ms(v["sensitivity"])[1],
                    "specificity_mean": _ms(v["specificity"])[0],
                    "specificity_sd": _ms(v["specificity"])[1],
                    "abstention_mean": _ms(v["abstention"])[0],
                    "abstention_sd": _ms(v["abstention"])[1],
                    "referral_mean": _ms(v["referral"])[0],
                    "referral_sd": _ms(v["referral"])[1],
                }
                for ck, v in draws_by_cohort.items()
            },
        }
    return {"zero_shot_tier_a_only": zs_results, "low_shot_adaptation_curve": curve}


def _signed_vlm_score(payload: Arm2FrontierVLMPayload) -> float:
    c = float(payload.confidence_pct) / 100.0
    return c if payload.biopsy_recommended else (1.0 - c)


def audit_fair_vlm_comparison() -> dict[str, Any]:
    print("[Audit 2/5] Fair VLM comparison (ROC, AUROC/AUPRC, matched-specificity, conformal Gemini)...", flush=True)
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
                "conf_dermfm_pos": int(a4.triage_action != TriageAction.LOW_RISK_MONITOR),
                "s_flash": _signed_vlm_score(fl),
                "flash_pos": int(bool(fl.biopsy_recommended)),
                "s_lite": _signed_vlm_score(li),
                "lite_pos": int(bool(li.biopsy_recommended)),
            }
        )
    rdf = pd.DataFrame(rows)

    def _roc_metrics(sub: pd.DataFrame, col: str) -> dict[str, Any]:
        y = sub["y"].to_numpy(dtype=np.int64)
        s = sub[col].to_numpy(dtype=np.float64)
        pids = sub["patient_uid"].astype(str).to_numpy()
        auroc = float(roc_auc_score(y, s))
        auprc = float(average_precision_score(y, s))
        b_roc, b_prc = [], []
        for idx in _cluster_bootstrap_indices(pids, 1000, seed=42):
            if len(np.unique(y[idx])) == 2:
                b_roc.append(float(roc_auc_score(y[idx], s[idx])))
                b_prc.append(float(average_precision_score(y[idx], s[idx])))
        fpr, tpr, thr = roc_curve(y, s)
        return {
            "auroc": auroc,
            "auroc_ci_low": _ci_pair(b_roc)["ci_low"],
            "auroc_ci_high": _ci_pair(b_roc)["ci_high"],
            "auprc": auprc,
            "auprc_ci_low": _ci_pair(b_prc)["ci_low"],
            "auprc_ci_high": _ci_pair(b_prc)["ci_high"],
            "fpr": [float(v) for v in fpr],
            "tpr": [float(v) for v in tpr],
            "thresholds": [float(v) if np.isfinite(v) else None for v in thr],
        }

    def _sens_at_spec(y: np.ndarray, s: np.ndarray, target_spec: float) -> dict[str, Any]:
        fpr, tpr, thr = roc_curve(y, s)
        spec_arr = 1.0 - fpr
        # Exact discrete point achieving spec >= target_spec with highest sensitivity
        valid = np.flatnonzero(spec_arr >= target_spec - 1e-12)
        best_i = int(valid[np.argmax(tpr[valid])]) if len(valid) else 0
        # Linear ROC interpolation at target_fpr = 1 - target_spec
        interp_sens = float(np.interp(1.0 - target_spec, fpr, tpr))
        return {
            "target_specificity": float(target_spec),
            "discrete_threshold": float(thr[best_i]) if np.isfinite(thr[best_i]) else None,
            "discrete_specificity": float(spec_arr[best_i]),
            "discrete_sensitivity": float(tpr[best_i]),
            "discrete_fn": int(round((1.0 - tpr[best_i]) * np.sum(y == 1))),
            "discrete_tn": int(round(spec_arr[best_i] * np.sum(y == 0))),
            "roc_interpolated_sensitivity": interp_sens,
        }

    # Continuous AUROC/AUPRC & matched specificity across OVERALL, FST_IV_VI, ACRAL
    cohorts_out: dict[str, Any] = {}
    for ck, sub in [
        ("OVERALL", rdf),
        ("FST_IV_VI", rdf[rdf["fst_stratum"] == "FST_IV_VI"]),
        ("ACRAL_GLABROUS", rdf[rdf["anatomical_domain"] == "ACRAL_GLABROUS"]),
    ]:
        y = sub["y"].to_numpy(dtype=np.int64)
        fl_spec = float(np.sum((y == 0) & (sub["flash_pos"].to_numpy() == 0)) / np.sum(y == 0))
        a4_spec = float(np.sum((y == 0) & (sub["conf_dermfm_pos"].to_numpy() == 0)) / np.sum(y == 0))
        cohorts_out[ck] = {
            "n": int(len(sub)),
            "n_mal": int(np.sum(y == 1)),
            "n_ben": int(np.sum(y == 0)),
            "dermfm_zero": _roc_metrics(sub, "p_dermfm"),
            "gemini_3_5_flash": _roc_metrics(sub, "s_flash"),
            "gemini_3_5_flash_lite": _roc_metrics(sub, "s_lite"),
            "matched_specificity": {
                "dermfm_at_flash_native_spec": _sens_at_spec(y, sub["p_dermfm"].to_numpy(), fl_spec),
                "flash_at_conformal_dermfm_spec": _sens_at_spec(y, sub["s_flash"].to_numpy(), a4_spec),
            },
        }

    # Exploratory Conformal-Wrapped Gemini 3.5 Flash: 5-fold patient-grouped label-conditional CV+
    def _cvplus_conformal_vlm(scores: np.ndarray, y: np.ndarray, groups: np.ndarray, strata: Optional[np.ndarray] = None) -> dict[str, Any]:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        referred = np.zeros(len(y), dtype=np.int64)
        abstained = np.zeros(len(y), dtype=np.int64)

        def _q_exact(arr: np.ndarray, alpha: float) -> float:
            n = len(arr)
            if n == 0:
                return 1.0
            k = int(math.ceil((n + 1) * (1.0 - alpha)))
            if k > n:
                return 1.0
            return float(np.sort(arr)[k - 1])

        for tr_idx, va_idx in sgkf.split(scores, y, groups):
            for i in va_idx:
                if strata is not None:
                    st_mask = strata[tr_idx] == strata[i]
                    tr_sub = tr_idx[st_mask]
                else:
                    tr_sub = tr_idx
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
    conf_flash_global = _cvplus_conformal_vlm(
        rdf["s_flash"].to_numpy(), rdf["y"].to_numpy(), rdf["patient_uid"].astype(str).to_numpy(), strata=None
    )
    conf_flash_strat = _cvplus_conformal_vlm(
        rdf["s_flash"].to_numpy(), rdf["y"].to_numpy(), rdf["patient_uid"].astype(str).to_numpy(), strata=strata_col
    )

    user_prompt_template = (
        "Patient age={age}, sex={sex}, anatomical_site={anatomical_site}, modality={modality}. "
        "Provide top_diagnosis, confidence_pct (0-100), biopsy_recommended (bool), and rationale."
    )
    return {
        "cohorts": cohorts_out,
        "conformal_wrapped_gemini_3_5_flash_global_cvplus": conf_flash_global,
        "conformal_wrapped_gemini_3_5_flash_stratified_cvplus": conf_flash_strat,
        "verbatim_gemini_prompts": {
            "system_prompt": FRONTIER_VLM_SYSTEM_PROMPT,
            "user_prompt_template": user_prompt_template,
            "temperature": 0.0,
            "structured_output_fields": ["top_diagnosis", "confidence_pct", "biopsy_recommended", "rationale"],
        },
    }


def audit_prevalence_adjusted_dca(existing_stats: dict[str, Any]) -> dict[str, Any]:
    print("[Audit 3/5] Prevalence-adjusted Decision Curve Analysis (2%, 5%, 10%, 20%, raw 52.2%)...", flush=True)
    df = pd.read_parquet(PROCESSED_DIR / "predictions_dermfm_zero.parquet")
    td = df[
        (df["split"] == "test")
        & (df["biopsy_proven"] == True)  # noqa: E712
        & (df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
    ].copy()
    y = td["malignancy_binary"].to_numpy(dtype=np.int64)
    p = np.clip(td["p_mal"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
    lp = np.log(p / (1.0 - p))
    pi0 = float(np.mean(y))
    sens_conf = float(existing_stats["backbones"]["dermfm_zero"]["overall"]["conformal_alpha_05"]["sensitivity"])
    spec_conf = float(existing_stats["backbones"]["dermfm_zero"]["overall"]["conformal_alpha_05"]["specificity"])

    grid = [round(0.02 + 0.01 * i, 2) for i in range(29)]
    key_pts = [0.02, 0.05, 0.10, 0.15, 0.20]
    out: dict[str, Any] = {"raw_test_prevalence": pi0, "prevalences": {}}

    for label, pi in [("2pct", 0.02), ("5pct", 0.05), ("10pct", 0.10), ("20pct", 0.20), ("raw_52.2pct", pi0)]:
        shift = math.log((pi * (1.0 - pi0)) / ((1.0 - pi) * pi0))
        p_adj = 1.0 / (1.0 + np.exp(-(lp + shift)))
        # Bayes-adjusted NB using fixed sensitivity/specificity scaled to prevalence pi
        def _nb_fixed(sens: float, spec: float, pt: float) -> float:
            return float(pi * sens - (1.0 - pi) * (1.0 - spec) * (pt / (1.0 - pt)))

        def _nb_cont(pt: float) -> float:
            pred = p_adj >= pt
            s_v = float(np.sum((y == 1) & pred) / np.sum(y == 1))
            sp_v = float(np.sum((y == 0) & (~pred)) / np.sum(y == 0))
            return _nb_fixed(s_v, sp_v, pt)

        def _nb_all(pt: float) -> float:
            return float(pi - (1.0 - pi) * (pt / (1.0 - pt)))

        out["prevalences"][label] = {
            "prevalence": float(pi),
            "key_thresholds": {
                f"{pt:.2f}": {
                    "conformal_dermfm_zero": _nb_fixed(sens_conf, spec_conf, pt),
                    "bayes_adjusted_p_mal": _nb_cont(pt),
                    "treat_all": _nb_all(pt),
                    "treat_none": 0.0,
                }
                for pt in key_pts
            },
            "grid": {
                "thresholds": grid,
                "conformal_dermfm_zero": [_nb_fixed(sens_conf, spec_conf, pt) for pt in grid],
                "bayes_adjusted_p_mal": [_nb_cont(pt) for pt in grid],
                "treat_all": [_nb_all(pt) for pt in grid],
                "treat_none": [0.0 for _ in grid],
            },
        }
    return out


def audit_all_pipeline_modules() -> dict[str, Any]:
    print("[Audit 4/5] Quantitative validation of MedSAM QC, MONET MLP, Derm7pt/BRAAFF & FAISS...", flush=True)
    device = resolve_device()
    print(f"      Device: {device}", flush=True)
    df = pd.read_parquet(PROCESSED_DIR / "predictions_dermfm_zero.parquet")
    td = df[
        (df["split"] == "test")
        & (df["biopsy_proven"] == True)  # noqa: E712
        & (df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
    ].reset_index(drop=True)
    td["fst_stratum"] = [
        derive_fst_stratum(int(v) if pd.notna(v) else None).value for v in td["fst_clinician"]
    ]

    # --- 4a. ZCA-Whitened FAISS Retrieval across all 2,238 test cases ---
    retriever = PhenotypeRetriever(
        bank_dir=EVIDENCE_BANK_DIR, cutoffs_path=PROCESSED_DIR / "retrieval_cutoffs.json"
    )
    train_bp = df[df["biopsy_proven"] == True]  # noqa: E712
    mal_lookup = train_bp.set_index("lesion_uid")["malignancy_binary"].astype(int).to_dict()

    ret_rows = []
    for row in td.itertuples(index=False):
        z = np.asarray(row.z_joint, dtype=np.float32)
        fst = derive_fst_stratum(int(row.fst_clinician) if pd.notna(row.fst_clinician) else None)
        res = retriever.query(
            backbone_id=BackboneId.DERMFM_ZERO,
            z_joint=z,
            modality=Modality(str(row.modality)),
            anatomical_domain=AnatomicalDomain(str(row.anatomical_domain)),
            fst_stratum=fst,
            k=3,
        )
        supported = res.support_status == RetrievalSupportStatus.SUPPORTED
        if supported and len(res.neighbors) == 3:
            nbr_y = [mal_lookup.get(n.lesion_uid, 0) for n in res.neighbors]
            y_true = int(row.malignancy_binary)
            p3 = float(sum(1 for ny in nbr_y if ny == y_true) / 3.0)
            maj_pred = int(sum(nbr_y) >= 2)
            mean_sim = float(np.mean([n.similarity for n in res.neighbors]))
        else:
            p3 = float("nan")
            maj_pred = -1
            mean_sim = float("nan")
        ret_rows.append(
            {
                "fst_stratum": str(row.fst_stratum),
                "anatomical_domain": str(row.anatomical_domain),
                "y": int(row.malignancy_binary),
                "supported": bool(supported),
                "fst_filter_applied": bool(res.fst_filter_applied),
                "concordance_at_3": p3,
                "maj_pred": maj_pred,
                "mean_sim": mean_sim,
            }
        )
    ret_df = pd.DataFrame(ret_rows)

    def _sum_ret(sub: pd.DataFrame) -> dict[str, Any]:
        sup = sub[sub["supported"]]
        n = int(len(sub))
        ns = int(len(sup))
        acc = float((sup["maj_pred"] == sup["y"]).mean()) if ns else None
        p3 = float(sup["concordance_at_3"].mean()) if ns else None
        sm = sup[sup["y"] == 1]
        sb = sup[sup["y"] == 0]
        return {
            "n_total": n,
            "n_supported": ns,
            "n_insufficient": n - ns,
            "insufficient_rate": float((n - ns) / n) if n else None,
            "fst_filter_applied_rate": float(sub["fst_filter_applied"].mean()) if n else None,
            "precision_at_3_concordance": p3,
            "majority_vote_accuracy": acc,
            "majority_vote_sensitivity": float((sm["maj_pred"] == 1).mean()) if len(sm) else None,
            "majority_vote_specificity": float((sb["maj_pred"] == 0).mean()) if len(sb) else None,
            "mean_top3_similarity": float(sup["mean_sim"].mean()) if ns else None,
        }

    faiss_audit = {
        "cutoff_used": float(retriever._cutoffs["dermfm_zero"]),
        "OVERALL": _sum_ret(ret_df),
        "FST_I_III": _sum_ret(ret_df[ret_df["fst_stratum"] == "FST_I_III"]),
        "FST_IV_VI": _sum_ret(ret_df[ret_df["fst_stratum"] == "FST_IV_VI"]),
        "ACRAL_GLABROUS": _sum_ret(ret_df[ret_df["anatomical_domain"] == "ACRAL_GLABROUS"]),
    }

    # --- 4b. DermFM-Zero LoRA embeddings for MONET MLP + Derm7pt / BRAAFF concept heads ---
    ckpt = torch.load(WEIGHTS_DIR / "v2_dermfm_zero.pt", map_location=device, weights_only=False)
    bb = BackboneAdapter(BackboneId.DERMFM_ZERO, pretrained=True, image_size=224, device=device).eval()
    bb.load_lora_state_dict(
        ckpt["backbone_lora_state_dict"],
        lora_r=int(ckpt.get("lora_r", 16)),
        lora_alpha=int(ckpt.get("lora_alpha", 32)),
        target_modules=list(ckpt.get("lora_target_modules", ["qkv", "proj"])),
    )
    bb.eval()

    qc_mlp = QCArtifactMLP(embed_dim=bb.embed_dim).to(device).eval()
    qc_mlp.load_state_dict(ckpt["qc_mlp_state_dict"], strict=True)
    concepts_net = ConceptRouter(embed_dim=bb.embed_dim).to(device).eval()
    concepts_net.load_state_dict(ckpt["concepts_state_dict"], strict=True)

    # Encode primary view (derm if present else clin) for MONET QC, and derm view for concept heads
    primary_paths = [
        str(r.derm_image_path) if pd.notna(r.derm_image_path) and str(r.derm_image_path).strip() else str(r.clin_image_path)
        for r in td.itertuples(index=False)
    ]
    n_td = len(td)
    primary_embs = torch.zeros((n_td, bb.embed_dim), dtype=torch.float32)
    t0 = time.monotonic()
    with torch.no_grad():
        for start in range(0, n_td, 64):
            chunk = primary_paths[start : start + 64]
            x = torch.stack([_prep_image_fast(p, bb.preprocess) for p in chunk], dim=0).to(device)
            feat, _ = bb.encode_image(x)
            primary_embs[start : start + len(chunk)] = feat.detach().cpu().float()
    print(f"      Encoded {n_td} primary test embeddings in {time.monotonic() - t0:.1f}s", flush=True)

    # MONET MLP evaluation on MILK10k (N=758) + warning rates on DDI/DDI-2
    onehot_map = {
        Modality.DERMOSCOPIC: [1.0, 0.0, 0.0],
        Modality.CLINICAL: [0.0, 1.0, 0.0],
        Modality.PAIRED: [0.0, 0.0, 1.0],
    }
    mod_oh = torch.tensor([onehot_map[Modality(str(m))] for m in td["modality"]], dtype=torch.float32)
    with torch.no_grad():
        monet_probs = torch.sigmoid(qc_mlp(primary_embs.to(device), mod_oh.to(device))).cpu().numpy()

    milk_idx = td.index[td["source_dataset"] == "milk10k"].tolist()
    monet_per_attr: dict[str, Any] = {}
    trained_attrs = ["ulceration_crust", "hair", "vasculature_vessels", "erythema", "pigmentation"]
    for a_idx, attr in enumerate(MONET_ARTIFACT_NAMES[:7]):
        y_vals, p_vals = [], []
        for i in milk_idx:
            raw = td.at[i, "monet_json"]
            if pd.notna(raw) and str(raw).strip():
                d = json.loads(str(raw))
                if attr in d:
                    y_vals.append(float(d[attr]))
                    p_vals.append(float(monet_probs[i, a_idx]))
        if len(y_vals) >= 10:
            ya, pa = np.asarray(y_vals), np.asarray(p_vals)
            yb = (ya >= 0.5).astype(int)
            r_val = float(pearsonr(ya, pa).statistic) if np.std(ya) > 0 and np.std(pa) > 0 else None
            auroc_val = float(roc_auc_score(yb, pa)) if len(np.unique(yb)) == 2 else None
            monet_per_attr[attr] = {
                "n": int(len(ya)),
                "n_pos_ge_05": int(np.sum(yb == 1)),
                "mae": float(np.mean(np.abs(ya - pa))),
                "pearson_r": r_val,
                "auroc_bin05": auroc_val,
                "trained_in_checkpoint": attr in trained_attrs,
            }
        else:
            monet_per_attr[attr] = {
                "n": int(len(y_vals)),
                "trained_in_checkpoint": False,
                "note": "JSON key mismatch during training (raw key uses extended suffix; head stayed untrained)",
            }

    def _warn_rate(sub_idx: list[int], is_clin: bool) -> dict[str, Any]:
        if is_clin:
            q_art = np.maximum(monet_probs[sub_idx, 6], monet_probs[sub_idx, 1])  # pen_ink, hair (ruler untrained)
        else:
            q_art = np.max(monet_probs[sub_idx][:, [6, 5, 1]], axis=1)  # pen_ink, gel_water_drop, hair
        return {
            "n": int(len(sub_idx)),
            "n_warn_ge_045": int(np.sum(q_art >= 0.45)),
            "warn_rate": float(np.mean(q_art >= 0.45)),
            "mean_q_art": float(np.mean(q_art)),
        }

    monet_audit = {
        "milk10k_attributes": monet_per_attr,
        "trained_attribute_macro_auroc": float(
            np.mean([monet_per_attr[a]["auroc_bin05"] for a in trained_attrs if monet_per_attr[a].get("auroc_bin05") is not None])
        ),
        "trained_attribute_macro_pearson_r": float(
            np.mean([monet_per_attr[a]["pearson_r"] for a in trained_attrs if monet_per_attr[a].get("pearson_r") is not None])
        ),
        "ruler_head_trained": bool(ckpt.get("ruler_head_trained", False)),
        "key_mismatch_note": "MILK10k/DDI-2 raw JSON uses 'skin_markings_pen_ink_purple_pen' and 'gel_water_drop_fluid_dermoscopy_liquid', leaving the 'pen_ink' and 'gel_water_drop' MLP outputs untrained in the frozen checkpoint.",
        "warning_rates": {
            "milk10k": _warn_rate(milk_idx, is_clin=False),
            "ddi": _warn_rate(td.index[td["source_dataset"] == "ddi"].tolist(), is_clin=True),
            "ddi2": _warn_rate(td.index[td["source_dataset"] == "ddi2"].tolist(), is_clin=True),
        },
    }

    # --- 4c. Derm7pt (N=94) & BRAAFF (BALD N=99) concept heads ---
    d7_idx = td.index[td["source_dataset"] == "derm7pt"].tolist()
    with torch.no_grad():
        d7_logits = concepts_net.derm7pt(primary_embs[d7_idx].to(device))
        d7_p, _, _ = concepts_net.derm7pt.calibrator.predict_with_ci(d7_logits)
        d7_p_np = d7_p.cpu().numpy()

    d7_per: dict[str, Any] = {}
    for k_idx, name in enumerate(DERM7PT_NAMES):
        ys = np.array([int(json.loads(str(td.at[i, "derm7pt_json"]))[name]) for i in d7_idx], dtype=int)
        ps = d7_p_np[:, k_idx]
        d7_per[name] = {
            "n": int(len(ys)),
            "n_pos": int(np.sum(ys == 1)),
            "auroc": float(roc_auc_score(ys, ps)) if len(np.unique(ys)) == 2 else None,
            "brier": float(brier_score_loss(ys, ps)),
        }

    bald_idx = td.index[td["source_dataset"] == "bald"].tolist()
    with torch.no_grad():
        br_logits = concepts_net.braaff(primary_embs[bald_idx].to(device))
        br_p, _, _ = concepts_net.braaff.calibrator.predict_with_ci(br_logits)
        br_p_np = br_p.cpu().numpy()

    br_per: dict[str, Any] = {}
    for k_idx, (name, w) in enumerate(BRAAFF_SPEC):
        ys_cont = np.array([float(json.loads(str(td.at[i, "braaff_json"]))[name]) for i in bald_idx], dtype=float)
        ys_bin = (ys_cont >= 0.5).astype(int)
        ps = br_p_np[:, k_idx]
        br_per[name] = {
            "n": int(len(ys_cont)),
            "n_pos_ge_05": int(np.sum(ys_bin == 1)),
            "weight": float(w),
            "auroc_bin05": float(roc_auc_score(ys_bin, ps)) if len(np.unique(ys_bin)) == 2 else None,
            "brier_cont": float(np.mean((ys_cont - ps) ** 2)),
            "mae_cont": float(np.mean(np.abs(ys_cont - ps))),
        }

    concepts_audit = {
        "derm7pt": {
            "n": int(len(d7_idx)),
            "macro_auroc": float(np.mean([v["auroc"] for v in d7_per.values() if v["auroc"] is not None])),
            "macro_brier": float(np.mean([v["brier"] for v in d7_per.values()])),
            "per_concept": d7_per,
        },
        "braaff": {
            "n": int(len(bald_idx)),
            "macro_auroc_bin05": float(np.mean([v["auroc_bin05"] for v in br_per.values() if v["auroc_bin05"] is not None])),
            "macro_brier_cont": float(np.mean([v["brier_cont"] for v in br_per.values()])),
            "per_concept": br_per,
        },
    }

    # --- 4d. MedSAM ROI QC Gate across all 2,238 test primary images ---
    # Free DermFM-Zero from MPS before loading MedSAM ViT-B
    del bb, qc_mlp, concepts_net, primary_embs
    if device.type == "mps":
        torch.mps.empty_cache()

    medsam_cache = PROCESSED_DIR / "audit_medsam_qc_test.parquet"
    if medsam_cache.exists() and len(pd.read_parquet(medsam_cache)) == n_td:
        print(f"      Reusing cached MedSAM QC audit ({medsam_cache.name})", flush=True)
        qc_df = pd.read_parquet(medsam_cache)
    else:
        from segment_anything import sam_model_registry

        print("      Loading MedSAM ViT-B on MPS for 2,238-image ROI QC audit...", flush=True)
        medsam = sam_model_registry["vit_b"](checkpoint=str(WEIGHTS_DIR / "medsam_vit_b.pth"))
        medsam.to(device=device)
        medsam.eval()
        qc_rows = []
        t1 = time.monotonic()
        for i, row in enumerate(td.itertuples(index=False)):
            p_path = primary_paths[i]
            with Image.open(Path(p_path)) as im:
                rgb_im = im.convert("RGB")
                if max(rgb_im.size) > 512:
                    rgb_im.thumbnail((512, 512), resample=Image.Resampling.BILINEAR)
                rgb = np.asarray(rgb_im, dtype=np.uint8)
            res = evaluate_qc_gate(
                image_rgb=rgb,
                modality=Modality(str(row.modality)),
                medsam_model=medsam,
                include_overlay=False,
            )
            qc_rows.append(
                {
                    "lesion_uid": str(row.lesion_uid),
                    "source_dataset": str(row.source_dataset),
                    "fst_stratum": str(row.fst_stratum),
                    "anatomical_domain": str(row.anatomical_domain),
                    "modality": str(row.modality),
                    "qc_status": res.status.value,
                    "mask_area_ratio": float(res.mask_area_ratio),
                    "sigma_roi_sq": float(res.sigma_roi_sq) if res.sigma_roi_sq is not None else float("nan"),
                    "flag": res.flagged_artifacts[0] if res.flagged_artifacts else "none",
                }
            )
            if (i + 1) % 250 == 0 or (i + 1) == n_td:
                rej = sum(1 for r in qc_rows if r["qc_status"] == QCStatus.RETAKE_REQUIRED.value)
                print(f"        MedSAM QC [{i + 1}/{n_td}] rejected={rej} elapsed={time.monotonic() - t1:.1f}s", flush=True)
        qc_df = pd.DataFrame(qc_rows)
        qc_df.to_parquet(medsam_cache, index=False)

    def _sum_qc(sub: pd.DataFrame) -> dict[str, Any]:
        n = int(len(sub))
        rej = int((sub["qc_status"] == QCStatus.RETAKE_REQUIRED.value).sum())
        n_roi = int((sub["flag"] == "invalid_lesion_roi").sum())
        n_blur = int((sub["flag"] == "severe_roi_blur").sum())
        return {
            "n": n,
            "n_pass": n - rej,
            "pass_rate": float((n - rej) / n) if n else None,
            "n_retake_required": rej,
            "rejection_rate": float(rej / n) if n else None,
            "n_invalid_lesion_roi": n_roi,
            "n_severe_roi_blur": n_blur,
            "median_mask_area_ratio": float(sub["mask_area_ratio"].median()) if n else None,
        }

    s13 = qc_df[qc_df["fst_stratum"] == "FST_I_III"]
    s46 = qc_df[qc_df["fst_stratum"] == "FST_IV_VI"]
    tab = [
        [int((s13["qc_status"] == "RETAKE_REQUIRED").sum()), int((s13["qc_status"] != "RETAKE_REQUIRED").sum())],
        [int((s46["qc_status"] == "RETAKE_REQUIRED").sum()), int((s46["qc_status"] != "RETAKE_REQUIRED").sum())],
    ]
    _, p_fisher = fisher_exact(tab, alternative="two-sided")

    medsam_audit = {
        "image_resize_max_side_px": 512,
        "OVERALL": _sum_qc(qc_df),
        "FST_I_III": _sum_qc(s13),
        "FST_IV_VI": _sum_qc(s46),
        "UNKNOWN_FST": _sum_qc(qc_df[qc_df["fst_stratum"] == "UNKNOWN_FST"]),
        "ACRAL_GLABROUS": _sum_qc(qc_df[qc_df["anatomical_domain"] == "ACRAL_GLABROUS"]),
        "BALD": _sum_qc(qc_df[qc_df["source_dataset"] == "bald"]),
        "fst_parity_fisher_exact_p": float(p_fisher),
    }

    return {
        "medsam_qc_gate": medsam_audit,
        "monet_artifact_mlp": monet_audit,
        "concept_heads": concepts_audit,
        "faiss_phenotype_retrieval": faiss_audit,
    }


def main() -> int:
    stats = json.loads(PAPER_STATS_PATH.read_text(encoding="utf-8"))
    zs_adapt = audit_zero_shot_and_site_adaptation()
    fair_vlm = audit_fair_vlm_comparison()
    prev_dca = audit_prevalence_adjusted_dca(stats)
    modules = audit_all_pipeline_modules()

    stats["tier_b_conformal_transfer_and_adaptation"] = zs_adapt
    stats["vlm_fair_benchmark_120"] = fair_vlm
    stats["prevalence_adjusted_dca_dermfm_zero"] = prev_dca
    stats["pipeline_module_audits"] = modules
    # Tag Audit 5 framing metadata cleanly
    stats["rag_faithfulness_audit_120"]["extractive_reframing"] = (
        "Empirical live audit motivates deterministic extractive chunk_id guideline injection "
        "(100% verbatim, zero local LLM quote rewriting) over free-text 8B generation."
    )

    PAPER_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== ALL 5 EXTENDED AUDITS SAVED TO paper_stats_verified.json ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
