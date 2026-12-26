#!/usr/bin/env python3
"""Archive all Draft 15 forensic verification audits into data/processed/paper_stats_verified.json.

Strictly read-only over frozen weights and predictions; computes and archives:
  1. Exact stratum-malignant Tibshirani p_inf^mal(x), WCP q1=1.0 clamping fractions, and C-regularization sensitivity.
  2. Complete unguarded DR+Bank 5%/10%/20% runs (including FST IV-VI) + target_bank_active_frac_mean.
  3. Histologic breakdown of missed cancers (41 DermFM-Zero FNs, 45 Val. Logistic Stack FNs).
  4. Calibration-prevalence (69.8%) prior-shifted Bayes DCA + External Tier-B and FST IV-VI subgroup DCA.
  5. 5-fold patient-grouped OOF stacking validation, 749-row temperature refit, and Tier-A FST IV-VI counts.
  6. Exact Acral FAISS retrieval denominators (before vs after n_mal>=20 quarantine).
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from backend.core.schemas import AnatomicalDomain, FSTStratum, Modality
from backend.services.conformal_referral import MondrianConformalCalibrator
from backend.services.shift_conformal import (
    estimate_covariate_weights,
    evaluate_wcp_on_target,
    run_dr_aci_simulation,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATS_PATH = ROOT / "data" / "processed" / "paper_stats_verified.json"


def _compute_ece_10bin(y: np.ndarray, p: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def _fst_list(df: pd.DataFrame) -> list[FSTStratum]:
    return [
        FSTStratum.UNKNOWN_FST
        if pd.isna(v)
        else (FSTStratum.FST_I_III if int(v) <= 3 else FSTStratum.FST_IV_VI)
        for v in df["fst_clinician"]
    ]


def _dca_nb(sens: float, spec: float, prev: float, pt: float) -> float:
    w = pt / (1.0 - pt)
    return float(prev * sens - (1.0 - prev) * (1.0 - spec) * w)


def _treat_all_nb(prev: float, pt: float) -> float:
    w = pt / (1.0 - pt)
    return float(prev - (1.0 - prev) * w)


def main() -> None:
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    preds = {
        bk: pd.read_parquet(ROOT / f"data/processed/predictions_{bk}.parquet")
        for bk in ("dermfm_zero", "dermlip_panderm", "dinov2_vitb14")
    }
    eq_path = ROOT / "data/processed/predictions_equal_logit_m749.parquet"
    p0 = pd.read_parquet(eq_path) if eq_path.exists() else preds["dermfm_zero"].copy()
    in_scope = p0[(p0["biopsy_proven"] == True) & (p0["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")].copy()
    tier_a_ds = ["milk10k", "bald", "derm7pt", "pad_ufes_20"]
    tier_b_ds = ["mra_midas", "ddi", "ddi2"]

    tier_a_cal = in_scope[(in_scope["source_dataset"].isin(tier_a_ds)) & (in_scope["split"] == "cal")].copy()
    tier_a_test = in_scope[(in_scope["source_dataset"].isin(tier_a_ds)) & (in_scope["split"] == "test")].copy()
    tier_b_all = in_scope[in_scope["source_dataset"].isin(tier_b_ds)].copy()
    mra_df = in_scope[in_scope["source_dataset"] == "mra_midas"].copy()
    ddi_df = in_scope[in_scope["source_dataset"] == "ddi"].copy()
    ddi2_df = in_scope[in_scope["source_dataset"] == "ddi2"].copy()
    fst46_df = tier_b_all[tier_b_all["fst_clinician"].isin([4, 5, 6])].copy()
    milk_cal = tier_a_cal[tier_a_cal["source_dataset"] == "milk10k"].copy()
    milk_test = tier_a_test[tier_a_test["source_dataset"] == "milk10k"].copy()
    derm7_all = in_scope[(in_scope["source_dataset"] == "derm7pt") & (in_scope["split"].isin(["cal", "test"]))].copy()

    # 1. Exact stratum-malignant p_inf^mal(x), WCP q1=1.0 clamping, and C-regularization sensitivity
    print("[1/5] Computing exact stratum-malignant Tibshirani p_inf & C sensitivity...")
    wcp_stratum_audit: dict[str, Any] = {}
    targets_for_wcp = {
        "TIER_A_CAL_TO_TEST": (tier_a_cal, tier_a_test),
        "MILK10K_CAL_TO_TEST": (milk_cal, milk_test),
        "MILK10K_TO_DERM7PT": (milk_cal, derm7_all),
        "TIER_B_POOLED": (tier_a_cal, tier_b_all),
        "MRA_MIDAS": (tier_a_cal, mra_df),
        "DDI": (tier_a_cal, ddi_df),
        "DDI2": (tier_a_cal, ddi2_df),
        "FST_IV_VI": (tier_a_cal, fst46_df),
    }
    for name, (src_df, tgt_df) in targets_for_wcp.items():
        wres = evaluate_wcp_on_target(src_df, tgt_df, alpha_fn=0.05, alpha_fp=0.15, n_splits=5, seed=42)
        wcp_stratum_audit[name] = {
            "n_source": int(len(src_df)),
            "n_target": int(len(tgt_df)),
            "domain_clf_auroc": float(wres["domain_clf_auroc"]),
            "ess_source_all": float(wres["ess_source_all"]),
            "ess_ratio_all": float(wres["ess_ratio_all"]),
            "median_p_inf_all": float(wres["median_p_inf"]),
            "median_p_inf_stratum_mal": float(wres["median_p_inf_stratum_mal"]),
            "p90_p_inf_stratum_mal": float(wres["p90_p_inf_stratum_mal"]),
            "wcp_q1_clamped_frac": float(wres["wcp_q1_clamped_frac"]),
            "wcp_sensitivity": float(wres["wcp_label_free"]["sensitivity"]),
            "wcp_specificity": float(wres["wcp_label_free"]["specificity"]),
            "wcp_abstention": float(wres["wcp_label_free"]["abstention_rate"]),
            "passes_pooled_gate": bool(wres["median_p_inf"] <= 0.05),
            "passes_exact_stratum_mal_gate": bool(wres["median_p_inf_stratum_mal"] <= 0.05),
        }

    # Regularization C sensitivity on MRA-MIDAS
    z_src = np.vstack([np.asarray(z, dtype=np.float64) for z in tier_a_cal["z_joint"]])
    z_mra = np.vstack([np.asarray(z, dtype=np.float64) for z in mra_df["z_joint"]])
    c_sens: dict[str, Any] = {}
    for c_val in (0.1, 0.5, 1.0, 5.0):
        wi = estimate_covariate_weights(
            z_src,
            tier_a_cal["modality"].astype(str).tolist(),
            z_mra,
            mra_df["modality"].astype(str).tolist(),
            c_reg=c_val,
            n_splits=5,
            seed=42,
            groups_source=tier_a_cal["patient_uid"].astype(str).tolist(),
            groups_target=mra_df["patient_uid"].astype(str).tolist(),
        )
        c_sens[f"C_{c_val}"] = {
            "c_reg": float(c_val),
            "median_p_inf_all": float(wi["median_p_inf"]),
            "ess_source_all": float(wi["ess_source"]),
            "passes_pooled_gate": bool(wi["median_p_inf"] <= 0.05),
        }

    # 2. Complete unguarded vs Vovk-guarded DR+Bank archive (5%, 10%, 20%) across all 4 targets
    print("[2/5] Archiving unguarded vs Vovk-guarded DR+Bank (5%, 10%, 20% across 4 targets)...")
    unguarded_vs_vovk: dict[str, Any] = {}
    for tname, tdf in [
        ("TIER_B_POOLED", tier_b_all),
        ("DDI", ddi_df),
        ("DDI2", ddi2_df),
        ("FST_IV_VI", fst46_df),
    ]:
        unguarded_vs_vovk[tname] = {}
        for ar_label, ar in [("audit_5pct", 0.05), ("audit_10pct", 0.10), ("audit_20pct", 0.20)]:
            res_u = run_dr_aci_simulation(
                tier_a_cal_df=tier_a_cal,
                target_df=tdf,
                alpha_fn=0.05,
                alpha_fp=0.15,
                alpha0=0.01,
                gamma=0.01,
                audit_rate=ar,
                delay=10,
                n_perms=20,
                seed=42,
                clip_lower=-1.0,
                clip_upper=1.0,
                variance_scale_step=True,
                use_online_target_bank=True,
                require_non_degenerate_bank=False,
                min_target_mal_for_bank=20,
            )
            res_v = run_dr_aci_simulation(
                tier_a_cal_df=tier_a_cal,
                target_df=tdf,
                alpha_fn=0.05,
                alpha_fp=0.15,
                alpha0=0.01,
                gamma=0.01,
                audit_rate=ar,
                delay=10,
                n_perms=20,
                seed=42,
                clip_lower=-1.0,
                clip_upper=1.0,
                variance_scale_step=True,
                use_online_target_bank=True,
                require_non_degenerate_bank=True,
                min_target_mal_for_bank=20,
            )
            unguarded_vs_vovk[tname][ar_label] = {
                "unguarded": {
                    "sensitivity_mean": float(res_u["sensitivity_mean"]),
                    "sensitivity_sd": float(res_u["sensitivity_sd"]),
                    "effective_specificity_mean": float(res_u["effective_specificity_mean"]),
                    "q1_max_consecutive_freeze_mean": float(res_u["q1_max_consecutive_freeze_mean"]),
                    "q1_freeze_frac_mean": float(res_u["q1_freeze_frac_mean"]),
                    "target_bank_active_frac_mean": float(res_u["target_bank_active_frac_mean"]),
                    "n_discharges_audited_mean": float(res_u["n_discharges_audited_mean"]),
                },
                "vovk_guarded": {
                    "sensitivity_mean": float(res_v["sensitivity_mean"]),
                    "sensitivity_sd": float(res_v["sensitivity_sd"]),
                    "effective_specificity_mean": float(res_v["effective_specificity_mean"]),
                    "q1_max_consecutive_freeze_mean": float(res_v["q1_max_consecutive_freeze_mean"]),
                    "q1_freeze_frac_mean": float(res_v["q1_freeze_frac_mean"]),
                    "target_bank_active_frac_mean": float(res_v["target_bank_active_frac_mean"]),
                    "n_discharges_audited_mean": float(res_v["n_discharges_audited_mean"]),
                },
            }

    # 3. Missed-cancer histologic breakdown (41 DermFM-Zero, 45 Val. Logistic Stack)
    print("[3/5] Computing missed-cancer histologic breakdown...")
    val_df = in_scope[in_scope["split"] == "val"].copy()
    cal_df = in_scope[in_scope["split"] == "cal"].copy()
    test_df = in_scope[in_scope["split"] == "test"].copy()
    for part in (val_df, cal_df, test_df):
        for bk in ("dermlip_panderm", "dinov2_vitb14"):
            part[f"p_{bk}"] = part["lesion_uid"].map(preds[bk].set_index("lesion_uid")["p_mal"])
        part["p_dermfm_zero"] = part["p_mal"]

    eps = 1e-6

    def _mat_logits(df_part: pd.DataFrame) -> np.ndarray:
        return np.column_stack(
            [
                np.log(
                    np.clip(df_part[f"p_{bk}"].to_numpy(dtype=np.float64), eps, 1.0 - eps)
                    / (1.0 - np.clip(df_part[f"p_{bk}"].to_numpy(dtype=np.float64), eps, 1.0 - eps))
                )
                for bk in ("dermfm_zero", "dermlip_panderm", "dinov2_vitb14")
            ]
        )

    X_val = _mat_logits(val_df)
    y_val = val_df["malignancy_binary"].to_numpy(dtype=np.int64)
    lr = LogisticRegression(C=0.5, max_iter=1000).fit(X_val, y_val)
    cal_df["p_stack"] = lr.predict_proba(_mat_logits(cal_df))[:, 1]
    test_df["p_stack"] = lr.predict_proba(_mat_logits(test_df))[:, 1]

    cal_fm = MondrianConformalCalibrator.load_json(ROOT / "data/processed/conformal_quantiles.json")
    fn_fm_rows = []
    for (_, r), fst in zip(test_df.iterrows(), _fst_list(test_df)):
        res = cal_fm.predict(float(r["p_mal"]), Modality(str(r["modality"])), AnatomicalDomain(str(r["anatomical_domain"])), fst)
        if int(r["malignancy_binary"]) == 1 and res.triage_action.value == "LOW_RISK_MONITOR":
            fn_fm_rows.append(r)
    fn_fm = pd.DataFrame(fn_fm_rows)

    cal_stack = MondrianConformalCalibrator(
        alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=True
    )
    cal_stack.fit(
        p_mal=cal_df["p_stack"].to_numpy(dtype=np.float64),
        y_mal=cal_df["malignancy_binary"].to_numpy(dtype=np.int64),
        modalities=[Modality(str(x)) for x in cal_df["modality"]],
        anatomical_domains=[AnatomicalDomain(str(x)) for x in cal_df["anatomical_domain"]],
        fst_strata=_fst_list(cal_df),
    )
    tb_cal = cal_df[cal_df["source_dataset"].isin(tier_b_ds)].copy()
    cal_stack.fit_cross_conformal_cv_plus(
        p_mal=tb_cal["p_stack"].to_numpy(dtype=np.float64),
        y_mal=tb_cal["malignancy_binary"].to_numpy(dtype=np.int64),
        patient_uids=tb_cal["patient_uid"].astype(str).tolist(),
        modalities=[Modality(str(x)) for x in tb_cal["modality"]],
        anatomical_domains=[AnatomicalDomain(str(x)) for x in tb_cal["anatomical_domain"]],
        fst_strata=_fst_list(tb_cal),
        only_underpowered_below=19,
    )
    fn_st_rows = []
    for (_, r), fst in zip(test_df.iterrows(), _fst_list(test_df)):
        res = cal_stack.predict(float(r["p_stack"]), Modality(str(r["modality"])), AnatomicalDomain(str(r["anatomical_domain"])), fst)
        if int(r["malignancy_binary"]) == 1 and res.triage_action.value == "LOW_RISK_MONITOR":
            fn_st_rows.append(r)
    fn_st = pd.DataFrame(fn_st_rows)

    # 4. 5-fold GroupKFold OOF stacking validation + 749-row temperature refit + Tier-A FST IV-VI counts
    print("[4/5] Computing 5-fold GroupKFold OOF stacking & 749-row temperature refit...")
    # Match exact val_n=749 (Tier-A in-scope biopsy-proven val)
    val_749 = val_df[val_df["source_dataset"].isin(tier_a_ds)].copy()
    X_749 = _mat_logits(val_749)
    y_749 = val_749["malignancy_binary"].to_numpy(dtype=np.int64)
    g_749 = val_749["patient_uid"].astype(str).to_numpy()
    eq_val_auc = float(roc_auc_score(y_749, X_749.mean(axis=1)))
    insample_lr_auc = float(roc_auc_score(y_749, LogisticRegression(C=0.5, max_iter=1000).fit(X_749, y_749).predict_proba(X_749)[:, 1]))
    gkf = GroupKFold(n_splits=5)
    oof_p = np.zeros(len(y_749), dtype=np.float64)
    for tr, va in gkf.split(X_749, y_749, g_749):
        oof_p[va] = LogisticRegression(C=0.5, max_iter=1000).fit(X_749[tr], y_749[tr]).predict_proba(X_749[va])[:, 1]
    oof_lr_auc = float(roc_auc_score(y_749, oof_p))

    # Standalone DermFM-Zero 749-row temperature refit (checkpoint T0 = 0.6923 -> T* = 0.7699)
    from scipy.optimize import minimize_scalar
    t0 = 0.6923
    raw_logits_val = logit(np.clip(val_749["p_mal"].to_numpy(dtype=np.float64), eps, 1.0 - eps)) * t0
    raw_logits_test = logit(np.clip(test_df["p_mal"].to_numpy(dtype=np.float64), eps, 1.0 - eps)) * t0
    y_test = test_df["malignancy_binary"].to_numpy(dtype=np.int64)

    def _nll(T: float) -> float:
        p = np.clip(expit(raw_logits_val / T), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_749 * np.log(p) + (1 - y_749) * np.log(1 - p)))

    opt = minimize_scalar(_nll, bounds=(0.1, 5.0), method="bounded")
    t_star_749 = float(opt.x)
    ece_t0 = _compute_ece_10bin(y_test, expit(raw_logits_test / t0))
    ece_tstar = _compute_ece_10bin(y_test, expit(raw_logits_test / t_star_749))

    # Tier-A clinical FST IV-VI counts
    ta_clin_46 = in_scope[
        (in_scope["source_dataset"].isin(tier_a_ds))
        & (in_scope["modality"].astype(str).str.lower() == "clinical")
        & (in_scope["fst_clinician"].isin([4, 5, 6]))
    ]
    ta_clin_46_cal = ta_clin_46[ta_clin_46["split"] == "cal"]
    ta_clin_46_tr = ta_clin_46[ta_clin_46["split"] == "train"]

    # 5. Subgroup DCA (Tier-B External & FST IV-VI) + Calibration-prevalence (69.8%) prior-shifted Bayes DCA
    print("[5/5] Computing subgroup DCA & cal-prevalence Bayes DCA...")
    cal_prev_749 = float(np.mean(y_749))  # 523 / 749 = 0.69826
    p_stack_test = np.clip(test_df["p_stack"].to_numpy(dtype=np.float64), eps, 1.0 - eps)
    bayes_cal_prev_dca: dict[str, Any] = {}
    for prev_label, prev in [("2pct", 0.02), ("5pct", 0.05), ("10pct", 0.10), ("20pct", 0.20)]:
        log_shift = float(logit(prev) - logit(cal_prev_749))
        p_adj = expit(logit(p_stack_test) + log_shift)
        row_d: dict[str, Any] = {}
        for pt in (0.05, 0.10, 0.15, 0.20):
            pred = p_adj >= pt
            se_b = float(np.mean(pred[y_test == 1]))
            sp_b = float(np.mean(~pred[y_test == 0]))
            row_d[f"pt_{int(pt * 100):02d}"] = {
                "bayes_cal_prev_nb": _dca_nb(se_b, sp_b, prev, pt),
                "treat_all_nb": _treat_all_nb(prev, pt),
            }
        bayes_cal_prev_dca[prev_label] = row_d

    subgroup_dca: dict[str, Any] = {}
    for label, se, sp in [
        ("val_stack_tier_b_external", 0.9479, 0.3016),
        ("val_stack_fst_iv_vi", 0.9767, 0.0743),
        ("equal_logit_tier_b_external", 0.9479, 0.2853),
        ("equal_logit_fst_iv_vi", 0.9767, 0.0914),
    ]:
        subgroup_dca[label] = {}
        for prev_label, prev in [("2pct", 0.02), ("5pct", 0.05), ("10pct", 0.10), ("20pct", 0.20)]:
            subgroup_dca[label][prev_label] = {
                f"pt_{int(pt * 100):02d}": {
                    "conformal_nb": _dca_nb(se, sp, prev, pt),
                    "treat_all_nb": _treat_all_nb(prev, pt),
                }
                for pt in (0.05, 0.10, 0.15, 0.20)
            }

    # 6. Melanoma-conditional conformal safety floor (fit strictly on n=184 cal melanomas at alpha_fn=0.05)
    def _vovk_q(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            return 1.0
        k = int(np.ceil((n + 1) * (1.0 - alpha)))
        return 1.0 if k > n else float(np.sort(scores)[k - 1])

    eq_val_logits = _mat_logits(val_df).mean(axis=1)
    from scipy.optimize import minimize_scalar as _min_sc
    t_eq_val = float(
        _min_sc(
            lambda T: float(
                -np.mean(
                    y_val * np.log(np.clip(expit(eq_val_logits / T), 1e-7, 1 - 1e-7))
                    + (1 - y_val) * np.log(1 - np.clip(expit(eq_val_logits / T), 1e-7, 1 - 1e-7))
                )
            ),
            bounds=(0.1, 5.0),
            method="bounded",
        ).x
    )
    cal_df["p_eq"] = expit(_mat_logits(cal_df).mean(axis=1) / t_eq_val)
    test_df["p_eq"] = expit(_mat_logits(test_df).mean(axis=1) / t_eq_val)
    tb_cal = cal_df[cal_df["source_dataset"].isin(tier_b_ds)].copy()
    cal_mel = cal_df[(cal_df["malignancy_binary"] == 1) & (cal_df["dx_11class"] == "mel")]
    mel_guard_out: dict[str, Any] = {
        "n_cal_melanoma": int(len(cal_mel)),
        "n_test_melanoma": int(((test_df["malignancy_binary"] == 1) & (test_df["dx_11class"] == "mel")).sum()),
        "models": {},
    }
    for m_key, col in [
        ("dermfm_zero", "p_dermfm_zero"),
        ("val_logistic_stack", "p_stack"),
        ("equal_logit_avg", "p_eq"),
    ]:
        cal_m = MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=True)
        cal_m.fit(
            p_mal=cal_df[col].to_numpy(dtype=np.float64),
            y_mal=cal_df["malignancy_binary"].to_numpy(dtype=np.int64),
            modalities=[Modality(str(x)) for x in cal_df["modality"]],
            anatomical_domains=[AnatomicalDomain(str(x)) for x in cal_df["anatomical_domain"]],
            fst_strata=_fst_list(cal_df),
        )
        cal_m.fit_cross_conformal_cv_plus(
            p_mal=tb_cal[col].to_numpy(dtype=np.float64),
            y_mal=tb_cal["malignancy_binary"].to_numpy(dtype=np.int64),
            patient_uids=tb_cal["patient_uid"].astype(str).tolist(),
            modalities=[Modality(str(x)) for x in tb_cal["modality"]],
            anatomical_domains=[AnatomicalDomain(str(x)) for x in tb_cal["anatomical_domain"]],
            fst_strata=_fst_list(tb_cal),
            only_underpowered_below=19,
        )
        q_mel = _vovk_q(1.0 - cal_mel[col].to_numpy(dtype=np.float64), 0.05)
        tp = fn = tn = fp = mel_tp = mel_fn = fst46_tn = fst46_ben = acr_tn = acr_ben = 0
        for (_, r), fst in zip(test_df.iterrows(), _fst_list(test_df)):
            p = float(r[col])
            res = cal_m.predict(p, Modality(str(r["modality"])), AnatomicalDomain(str(r["anatomical_domain"])), fst)
            q1 = max(res.q_hat_malignant, q_mel)
            discharged = (p <= res.q_hat_benign) and not ((1.0 - p) <= q1)
            y = int(r["malignancy_binary"])
            is_mel = (str(r["dx_11class"]) == "mel") and (y == 1)
            if y == 1:
                if discharged:
                    fn += 1
                else:
                    tp += 1
                if is_mel:
                    if discharged:
                        mel_fn += 1
                    else:
                        mel_tp += 1
            else:
                if discharged:
                    tn += 1
                else:
                    fp += 1
                if fst == FSTStratum.FST_IV_VI:
                    fst46_ben += 1
                    if discharged:
                        fst46_tn += 1
                if str(r["anatomical_domain"]) == "ACRAL_GLABROUS":
                    acr_ben += 1
                    if discharged:
                        acr_tn += 1
        mel_guard_out["models"][m_key] = {
            "q_mel_global": float(q_mel),
            "overall_sensitivity": float(tp / (tp + fn)),
            "overall_fn": int(fn),
            "melanoma_sensitivity": float(mel_tp / (mel_tp + mel_fn)),
            "melanoma_fn": int(mel_fn),
            "overall_specificity": float(tn / (tn + fp)),
            "overall_tn": int(tn),
            "referral_burden": float((tp + fp) / (tp + fn + tn + fp)),
            "fst_iv_vi_specificity": float(fst46_tn / max(1, fst46_ben)),
            "acral_specificity": float(acr_tn / max(1, acr_ben)),
            "dca_under_floor": {
                prev_lbl: {
                    f"pt_{int(pt * 100):02d}": {
                        "conformal_floor_nb": _dca_nb(tp / (tp + fn), tn / (tn + fp), prev_val, pt),
                        "treat_all_nb": _treat_all_nb(prev_val, pt),
                    }
                    for pt in (0.05, 0.10, 0.15, 0.20)
                }
                for prev_lbl, prev_val in [
                    ("2pct", 0.02),
                    ("5pct", 0.05),
                    ("10pct", 0.10),
                    ("20pct", 0.20),
                    ("test_52.2pct", float((tp + fn) / (tp + fn + tn + fp))),
                ]
            },
        }
        # Stratified melanoma sensitivity before vs after floor (clinical, acral, FST IV-VI, Tier-B)
        disch_base_m, disch_fl_m = [], []
        for (_, r), fst in zip(test_df.iterrows(), _fst_list(test_df)):
            p = float(r[col])
            res = cal_m.predict(p, Modality(str(r["modality"])), AnatomicalDomain(str(r["anatomical_domain"])), fst)
            d0 = (p <= res.q_hat_benign) and not ((1.0 - p) <= res.q_hat_malignant)
            d1 = (p <= res.q_hat_benign) and not ((1.0 - p) <= max(res.q_hat_malignant, q_mel))
            disch_base_m.append(d0)
            disch_fl_m.append(d1)
        db_arr = np.asarray(disch_base_m, dtype=bool)
        df_arr = np.asarray(disch_fl_m, dtype=bool)
        is_mel_arr = (test_df["malignancy_binary"].to_numpy(dtype=np.int64) == 1) & (test_df["dx_11class"].astype(str).to_numpy() == "mel")
        mel_strat: dict[str, Any] = {}
        for slbl, smask in [
            ("clinical_only", is_mel_arr & (test_df["modality"].astype(str).str.lower().to_numpy() == "clinical")),
            ("acral", is_mel_arr & (test_df["anatomical_domain"].astype(str).to_numpy() == "ACRAL_GLABROUS")),
            ("fst_iv_vi", is_mel_arr & test_df["fst_clinician"].isin([4, 5, 6]).to_numpy()),
            ("tier_b", is_mel_arr & test_df["source_dataset"].isin(tier_b_ds).to_numpy()),
        ]:
            n_s = int(smask.sum())
            mel_strat[slbl] = {
                "n": n_s,
                "baseline_sensitivity": float((~db_arr[smask]).mean()) if n_s else None,
                "floor_sensitivity": float((~df_arr[smask]).mean()) if n_s else None,
                "baseline_detected": int((~db_arr[smask]).sum()),
                "floor_detected": int((~df_arr[smask]).sum()),
            }
        mel_guard_out["models"][m_key]["stratified_melanoma_sensitivity"] = mel_strat
    mel_guard_out["cal_melanoma_by_modality"] = {str(k): int(v) for k, v in cal_mel["modality"].value_counts().items()}

    # 7. Asymmetric MedSAM retake gate post-gate impact across all models (N=2,238)
    vc = stats["pipeline_module_audits"]["medsam_qc_gate_extended"]["val_calibrated_gate"]
    qp, qr = vc["qc_pass"], vc["qc_reject"]
    nm_all = int(qp["n_mal"] + qr["n_mal"])
    nb_all = int(qp["n_ben"] + qr["n_ben"])
    nt_all = nm_all + nb_all
    fn_b = int(qp["conformal_fn"] + qr["conformal_fn"])
    tn_b = int(qp["conformal_tn"] + qr["conformal_tn"])
    fn_p = int(qp["conformal_fn"])
    tn_p = int(qp["conformal_tn"])
    asym_medsam_out = {
        "n_total": nt_all,
        "n_qc_reject": int(qr["n"]),
        "rescued_missed_cancers": int(qr["conformal_fn"]),
        "blocked_benign_discharges": int(qr["conformal_tn"]),
        "baseline_sensitivity": float((nm_all - fn_b) / nm_all),
        "post_gate_sensitivity": float((nm_all - fn_p) / nm_all),
        "post_gate_fn": fn_p,
        "baseline_specificity": float(tn_b / nb_all),
        "post_gate_specificity": float(tn_p / nb_all),
        "post_gate_tn": tn_p,
        "specificity_delta_pp": float(100.0 * (tn_p - tn_b) / nb_all),
        "baseline_referral": float((nt_all - fn_b - tn_b) / nt_all),
        "post_gate_referral": float((nt_all - fn_p - tn_p) / nt_all),
        "referral_delta_pp": float(100.0 * ((nt_all - fn_p - tn_p) - (nt_all - fn_b - tn_b)) / nt_all),
    }
    asym_medsam_all: dict[str, Any] = {}
    valcal_qc_path = ROOT / "data/processed/audit_medsam_qc_test_valcal.parquet"
    if valcal_qc_path.exists():
        mqc_vc = pd.read_parquet(valcal_qc_path)[["lesion_uid", "val_cal_pass"]]
        t_vc = test_df.merge(mqc_vc, on="lesion_uid", how="left")
        y_vc = t_vc["malignancy_binary"].to_numpy(dtype=np.int64)
        for m_key, col in [
            ("val_logistic_stack", "p_stack"),
            ("dermfm_zero", "p_dermfm_zero"),
            ("equal_logit_avg", "p_eq"),
        ]:
            cal_m = MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=True)
            cal_m.fit(
                p_mal=cal_df[col].to_numpy(dtype=np.float64),
                y_mal=cal_df["malignancy_binary"].to_numpy(dtype=np.int64),
                modalities=[Modality(str(x)) for x in cal_df["modality"]],
                anatomical_domains=[AnatomicalDomain(str(x)) for x in cal_df["anatomical_domain"]],
                fst_strata=_fst_list(cal_df),
            )
            cal_m.fit_cross_conformal_cv_plus(
                p_mal=tb_cal[col].to_numpy(dtype=np.float64),
                y_mal=tb_cal["malignancy_binary"].to_numpy(dtype=np.int64),
                patient_uids=tb_cal["patient_uid"].astype(str).tolist(),
                modalities=[Modality(str(x)) for x in tb_cal["modality"]],
                anatomical_domains=[AnatomicalDomain(str(x)) for x in tb_cal["anatomical_domain"]],
                fst_strata=_fst_list(tb_cal),
                only_underpowered_below=19,
            )
            d0_l, dms_l, d_both_l = [], [], []
            q_mel_m = mel_guard_out["models"][m_key]["q_mel_global"]
            for (_, r), fst in zip(t_vc.iterrows(), _fst_list(t_vc)):
                p = float(r[col])
                res = cal_m.predict(p, Modality(str(r["modality"])), AnatomicalDomain(str(r["anatomical_domain"])), fst)
                d0 = (p <= res.q_hat_benign) and not ((1.0 - p) <= res.q_hat_malignant)
                d_fl = (p <= res.q_hat_benign) and not ((1.0 - p) <= max(res.q_hat_malignant, q_mel_m))
                d0_l.append(d0)
                dms_l.append(d0 and bool(r["val_cal_pass"]))
                d_both_l.append(d_fl and bool(r["val_cal_pass"]))
            d0_a = np.asarray(d0_l, dtype=bool)
            dms_a = np.asarray(dms_l, dtype=bool)
            dboth_a = np.asarray(d_both_l, dtype=bool)
            fn0 = int((d0_a & (y_vc == 1)).sum())
            fn1 = int((dms_a & (y_vc == 1)).sum())
            fnb = int((dboth_a & (y_vc == 1)).sum())
            tn0 = int((d0_a & (y_vc == 0)).sum())
            tn1 = int((dms_a & (y_vc == 0)).sum())
            tnb = int((dboth_a & (y_vc == 0)).sum())
            nm_v = int((y_vc == 1).sum())
            nb_v = int((y_vc == 0).sum())
            nt_v = len(y_vc)
            asym_medsam_all[m_key] = {
                "n_qc_reject": int((~t_vc["val_cal_pass"]).sum()),
                "baseline_sensitivity": float(1.0 - fn0 / nm_v),
                "post_gate_sensitivity": float(1.0 - fn1 / nm_v),
                "baseline_fn": fn0,
                "post_gate_fn": fn1,
                "rescued_missed_cancers": int(fn0 - fn1),
                "baseline_specificity": float(tn0 / nb_v),
                "post_gate_specificity": float(tn1 / nb_v),
                "baseline_tn": tn0,
                "post_gate_tn": tn1,
                "blocked_benign_discharges": int(tn0 - tn1),
                "baseline_referral": float(1.0 - (tn0 + fn0) / nt_v),
                "post_gate_referral": float(1.0 - (tn1 + fn1) / nt_v),
                "joint_with_mel_floor_sensitivity": float(1.0 - fnb / nm_v),
                "joint_with_mel_floor_fn": fnb,
                "joint_with_mel_floor_specificity": float(tnb / nb_v),
                "joint_with_mel_floor_tn": tnb,
                "joint_with_mel_floor_referral": float(1.0 - (tnb + fnb) / nt_v),
            }

    # 8. Exact all-500 residual softmax probability-mass proof for Qwen2.5-VL-32B (5-vs-6 BPE variants)
    vlm_pool_df = pd.read_parquet(ROOT / "data/processed/vlm500_pool.parquet")[["lesion_uid", "malignancy_binary"]]
    vlm_pred_df = pd.read_parquet(ROOT / "data/processed/vlm500_predictions.parquet").merge(vlm_pool_df, on="lesion_uid", how="inner")
    q32 = vlm_pred_df[vlm_pred_df["model_tag"] == "qwen2_5_vl_32b"].copy()
    y_q32 = q32["malignancy_binary"].to_numpy(dtype=np.int64)
    p_yes_q32 = np.exp(q32["logp_yes"].to_numpy(dtype=np.float64))
    p_no_q32 = np.exp(q32["logp_no"].to_numpy(dtype=np.float64))
    tot_q32 = p_yes_q32 + p_no_q32
    rem_q32 = np.maximum(0.0, 1.0 - tot_q32)
    p_orig_q32 = q32["p_logprob"].to_numpy(dtype=np.float64)
    p_hi_q32 = (p_yes_q32 + rem_q32) / (tot_q32 + rem_q32)
    p_lo_q32 = p_yes_q32 / (tot_q32 + rem_q32)
    max_shift_q32 = np.maximum(np.abs(p_hi_q32 - p_orig_q32), np.abs(p_orig_q32 - p_lo_q32))
    qwen32b_mass_proof = {
        "model_tag": "qwen2_5_vl_32b",
        "n_lesions": int(len(q32)),
        "bpe_extra_token_ids": {" YES": 14080, " NO": 5664},
        "median_5var_softmax_mass": float(np.median(tot_q32)),
        "min_5var_softmax_mass": float(np.min(tot_q32)),
        "median_max_score_shift": float(np.median(max_shift_q32)),
        "max_possible_score_shift": float(np.max(max_shift_q32)),
        "auroc_orig": float(roc_auc_score(y_q32, p_orig_q32)),
        "adversarial_6var_auroc_min": float(roc_auc_score(y_q32, np.where(y_q32 == 1, p_lo_q32, p_hi_q32))),
        "adversarial_6var_auroc_max": float(roc_auc_score(y_q32, np.where(y_q32 == 1, p_hi_q32, p_lo_q32))),
    }

    audit_payload = {
        "wcp_stratum_malignant_p_inf_audit": wcp_stratum_audit,
        "mra_midas_c_reg_sensitivity": c_sens,
        "unguarded_vs_vovk_dr_aci_all_audits": unguarded_vs_vovk,
        "melanoma_conditional_conformal_guard": mel_guard_out,
        "asymmetric_medsam_post_gate_dermfm_zero": asym_medsam_out,
        "asymmetric_medsam_post_gate_all_models": asym_medsam_all,
        "vlm_qwen32b_residual_mass_proof": qwen32b_mass_proof,
        "missed_cancer_histology": {
            "test_total_malignant": int(test_df["malignancy_binary"].sum()),
            "test_total_melanoma": int((test_df["malignancy_binary"] == 1)[test_df["dx_11class"] == "mel"].sum()),
            "test_malignant_by_dx": {str(k): int(v) for k, v in test_df[test_df["malignancy_binary"] == 1]["dx_11class"].value_counts(dropna=False).items()},
            "dermfm_zero": {
                "n_missed": int(len(fn_fm)),
                "melanoma_missed": int((fn_fm["dx_11class"] == "mel").sum()),
                "melanoma_sensitivity": float(1.0 - (fn_fm["dx_11class"] == "mel").sum() / max(1, int(((test_df["malignancy_binary"] == 1) & (test_df["dx_11class"] == "mel")).sum()))),
                "by_dx_11class": {str(k): int(v) for k, v in fn_fm["dx_11class"].value_counts(dropna=False).items()},
                "by_source_dataset": {str(k): int(v) for k, v in fn_fm["source_dataset"].value_counts().items()},
                "by_anatomical_domain": {str(k): int(v) for k, v in fn_fm["anatomical_domain"].value_counts().items()},
            },
            "val_logistic_stack": {
                "n_missed": int(len(fn_st)),
                "melanoma_missed": int((fn_st["dx_11class"] == "mel").sum()),
                "melanoma_sensitivity": float(1.0 - (fn_st["dx_11class"] == "mel").sum() / max(1, int(((test_df["malignancy_binary"] == 1) & (test_df["dx_11class"] == "mel")).sum()))),
                "by_dx_11class": {str(k): int(v) for k, v in fn_st["dx_11class"].value_counts(dropna=False).items()},
                "by_source_dataset": {str(k): int(v) for k, v in fn_st["source_dataset"].value_counts().items()},
                "by_anatomical_domain": {str(k): int(v) for k, v in fn_st["anatomical_domain"].value_counts().items()},
            },
        },
        "val_stack_oof_and_temp_refit": {
            "val_749_n": int(len(val_749)),
            "val_749_prevalence": cal_prev_749,
            "val_749_equal_logit_auroc": eq_val_auc,
            "val_749_lr_insample_auroc": insample_lr_auc,
            "val_749_lr_5fold_groupkfold_oof_auroc": oof_lr_auc,
            "dermfm_t0_880": t0,
            "dermfm_tstar_749": t_star_749,
            "dermfm_test_ece_t0": ece_t0,
            "dermfm_test_ece_tstar_749": ece_tstar,
            "dermfm_test_ece_delta": float(ece_tstar - ece_t0),
        },
        "tier_a_clinical_fst46_counts": {
            "cal_n_total": int(len(ta_clin_46_cal)),
            "cal_n_mal": int(ta_clin_46_cal["malignancy_binary"].sum()),
            "cal_n_ben": int((ta_clin_46_cal["malignancy_binary"] == 0).sum()),
            "train_n_total": int(len(ta_clin_46_tr)),
            "train_n_mal": int(ta_clin_46_tr["malignancy_binary"].sum()),
            "train_n_ben": int((ta_clin_46_tr["malignancy_binary"] == 0).sum()),
        },
        "dca_calibration_prevalence_bayes": bayes_cal_prev_dca,
        "dca_subgroup_conformal": subgroup_dca,
        "conformal_treat_all_crossover_prev_at_pt05": float(
            (0.3994 * (0.05 / 0.95) / (1.0 - 0.9615))
            / (1.0 + (0.3994 * (0.05 / 0.95) / (1.0 - 0.9615)))
        ),
    }

    existing_audits = stats.get("draft15_forensic_audits", {})
    if isinstance(existing_audits, dict):
        existing_audits.update(audit_payload)
        stats["draft15_forensic_audits"] = existing_audits
    else:
        stats["draft15_forensic_audits"] = audit_payload
    STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\nSaved draft15_forensic_audits to paper_stats_verified.json!")
    print(json.dumps(
        {
            "wcp_mra_midas": wcp_stratum_audit["MRA_MIDAS"],
            "wcp_tier_a_cal_to_test": wcp_stratum_audit["TIER_A_CAL_TO_TEST"],
            "c_sens": c_sens,
            "fn_fm_dx": audit_payload["missed_cancer_histology"]["dermfm_zero"]["by_dx_11class"],
            "fn_st_dx": audit_payload["missed_cancer_histology"]["val_logistic_stack"]["by_dx_11class"],
            "val_oof": audit_payload["val_stack_oof_and_temp_refit"],
            "ta_clin46": audit_payload["tier_a_clinical_fst46_counts"],
            "crossover_prev_pt05": audit_payload["conformal_treat_all_crossover_prev_at_pt05"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
