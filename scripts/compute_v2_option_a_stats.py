#!/usr/bin/env python3
"""Compute and archive all verified Option-A Manuscript V2 statistics (strictly read-only over frozen predictions).

Adds to data/processed/paper_stats_verified.json under `option_a_v2_stats`:
  1. Matched 749-row biopsy-proven Tier-A validation temperature scaling for all 3 standalone backbones
     (eliminating the 880-vs-749 validation mismatch) + OOF-selected Equal-Logit primary ensemble.
  2. Exact Equal-Logit primary metrics on N=2,238 test set, stratified melanoma dilution & melanoma-conditional
     conformal floor (overall, clinical-only, acral, FST IV-VI, Tier-B) and full prevalence-adjusted DCA
     (2%, 5%, 10%, 20%, 52.2%) for BOTH unprotected conformal and melanoma-safe floor (plus Tier-B & FST IV-VI).
  3. Exact Equal-Logit performance on VLM-500 (Overall 500, Tier-B 303, FST IV-VI 218, Acral 113, Nested 120)
     with exact paired DeLong P-values AND Holm-Bonferroni family-wise adjusted P-values across all primary tests.
  4. Exact Table 1 split metrics: zero-shot discrimination/calibration vs 50% site-calibrated conformal.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from backend.core.schemas import AnatomicalDomain, FSTStratum, Modality
from backend.services.conformal_referral import MondrianConformalCalibrator

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATS_PATH = ROOT / "data" / "processed" / "paper_stats_verified.json"


def _fst_list(df: pd.DataFrame) -> list[FSTStratum]:
    return [
        FSTStratum.UNKNOWN_FST
        if pd.isna(v)
        else (FSTStratum.FST_I_III if int(v) <= 3 else FSTStratum.FST_IV_VI)
        for v in df["fst_clinician"]
    ]


def _cluster_boot_p(
    y: np.ndarray, s1: np.ndarray, s2: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> float:
    """Two-sided paired patient-cluster bootstrap P-value for AUROC difference (s1 vs s2)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    g_idx = {g: np.where(groups == g)[0] for g in uniq}
    diffs = []
    for _ in range(n_boot):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([g_idx[g] for g in samp])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        diffs.append(float(roc_auc_score(yb, s1[idx]) - roc_auc_score(yb, s2[idx])))
    arr = np.asarray(diffs, dtype=float)
    p_lo = float((np.sum(arr <= 0.0) + 1.0) / (len(arr) + 1.0))
    p_hi = float((np.sum(arr >= 0.0) + 1.0) / (len(arr) + 1.0))
    return float(min(1.0, 2.0 * min(p_lo, p_hi)))


def _vovk_q(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.0
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    return 1.0 if k > n else float(np.sort(scores)[k - 1])


def _ece_10bin(y: np.ndarray, p: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def _cal_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    from scipy.optimize import minimize

    eps = 1e-6
    p_c = np.clip(p, eps, 1.0 - eps)
    lp = logit(p_c)

    def nll_ab(ab: np.ndarray) -> float:
        a, b = ab
        z = np.clip(a + b * lp, -30.0, 30.0)
        q = expit(z)
        return float(-np.mean(y * np.log(np.clip(q, 1e-12, 1.0)) + (1 - y) * np.log(np.clip(1 - q, 1e-12, 1.0))))

    res_ab = minimize(nll_ab, np.array([0.0, 1.0]), method="BFGS")
    slope = float(res_ab.x[1])

    def nll_citl(a: np.ndarray) -> float:
        z = np.clip(a[0] + lp, -30.0, 30.0)
        q = expit(z)
        return float(-np.mean(y * np.log(np.clip(q, 1e-12, 1.0)) + (1 - y) * np.log(np.clip(1 - q, 1e-12, 1.0))))

    res_c = minimize(nll_citl, np.array([0.0]), method="BFGS")
    citl = float(res_c.x[0])
    return {
        "slope": slope,
        "citl": citl,
        "oe_ratio": float(np.sum(y) / max(1e-12, np.sum(p_c))),
        "brier": float(np.mean((p_c - y) ** 2)),
        "ece": _ece_10bin(y, p_c),
    }


def _delong_two_sample_p(y_true: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> float:
    """Exact two-sided paired DeLong test for correlated ROC curves."""
    y = np.asarray(y_true, dtype=np.int64)
    pos = y == 1
    neg = y == 0
    m, n = int(pos.sum()), int(neg.sum())
    if m < 2 or n < 2:
        return 1.0

    def _placements(scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        sp = scores[pos][:, None]
        sn = scores[neg][None, :]
        cmp = (sp > sn).astype(np.float64) + 0.5 * (sp == sn).astype(np.float64)
        v10 = cmp.mean(axis=1)
        v01 = cmp.mean(axis=0)
        return float(v10.mean()), v10, v01

    auc1, v10_1, v01_1 = _placements(np.asarray(s1, dtype=np.float64))
    auc2, v10_2, v01_2 = _placements(np.asarray(s2, dtype=np.float64))
    s10 = np.cov(np.vstack([v10_1, v10_2]), ddof=1)
    s01 = np.cov(np.vstack([v01_1, v01_2]), ddof=1)
    cov = s10 / m + s01 / n
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        return 1.0 if abs(auc1 - auc2) < 1e-12 else 0.0
    z = abs(auc1 - auc2) / np.sqrt(var)
    return float(2.0 * norm.sf(z))


def _holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, (m - idx) * float(p))
        running_max = max(running_max, adj)
        out[k] = float(running_max)
    return out


def _cluster_boot_ci(y: np.ndarray, s: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    g2idx = {g: np.where(groups == g)[0] for g in uniq}
    aucs = []
    for _ in range(n_boot):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([g2idx[g] for g in samp])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        aucs.append(float(roc_auc_score(yb, s[idx])))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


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
    p0 = preds["dermfm_zero"].copy()
    in_scope = p0[(p0["biopsy_proven"] == True) & (p0["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")].copy()  # noqa: E712
    for bk in ("dermfm_zero", "dermlip_panderm", "dinov2_vitb14"):
        in_scope = in_scope.merge(
            preds[bk][["lesion_uid", "p_mal"]].rename(columns={"p_mal": f"p_{bk}"}),
            on="lesion_uid",
            how="inner",
        )

    tier_a_ds = ["milk10k", "bald", "derm7pt", "pad_ufes_20"]
    tier_b_ds = ["mra_midas", "ddi", "ddi2"]
    val_df = in_scope[(in_scope["split"] == "val") & (in_scope["source_dataset"].isin(tier_a_ds))].copy()
    cal_df = in_scope[in_scope["split"] == "cal"].copy()
    test_df = in_scope[in_scope["split"] == "test"].copy()
    assert len(val_df) == 749 and len(test_df) == 2238

    eps = 1e-6
    y_val = val_df["malignancy_binary"].to_numpy(dtype=np.int64)
    g_val = val_df["patient_uid"].astype(str).to_numpy()
    y_test = test_df["malignancy_binary"].to_numpy(dtype=np.int64)

    # 1. Matched 749-row validation temperature scaling for ALL 3 backbones + Equal-Logit + Val Logistic Stack
    import torch

    ckpt_t0 = {}
    for bk in ("dermfm_zero", "dermlip_panderm", "dinov2_vitb14"):
        ck_meta = torch.load(ROOT / f"data/weights/v2_{bk}.pt", map_location="cpu", weights_only=False)
        ckpt_t0[bk] = float(ck_meta["temperature"])
    matched_val_temp: dict[str, Any] = {}
    for bk in ("dermfm_zero", "dermlip_panderm", "dinov2_vitb14"):
        raw_val = logit(np.clip(val_df[f"p_{bk}"].to_numpy(float), eps, 1 - eps)) * ckpt_t0[bk]
        raw_cal = logit(np.clip(cal_df[f"p_{bk}"].to_numpy(float), eps, 1 - eps)) * ckpt_t0[bk]
        raw_test = logit(np.clip(test_df[f"p_{bk}"].to_numpy(float), eps, 1 - eps)) * ckpt_t0[bk]

        def _nll(T: float) -> float:
            q = np.clip(expit(raw_val / T), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(y_val * np.log(q) + (1 - y_val) * np.log(1 - q)))

        t_star = float(minimize_scalar(_nll, bounds=(0.1, 5.0), method="bounded").x)
        val_df[f"p_{bk}_m749"] = expit(raw_val / t_star)
        cal_df[f"p_{bk}_m749"] = expit(raw_cal / t_star)
        test_df[f"p_{bk}_m749"] = expit(raw_test / t_star)
        matched_val_temp[bk] = {
            "t_ckpt_880": ckpt_t0[bk],
            "t_matched_749": t_star,
            "test_cal_matched_749": _cal_metrics(y_test, test_df[f"p_{bk}_m749"].to_numpy(float)),
        }

    def _mat_logits(d: pd.DataFrame) -> np.ndarray:
        """True unscaled raw logits z_b = logit(p_b) * T_ckpt_880[b], eliminating any T_880 leakage."""
        return np.column_stack([
            logit(np.clip(d["p_dermfm_zero"].to_numpy(float), eps, 1 - eps)) * ckpt_t0["dermfm_zero"],
            logit(np.clip(d["p_dermlip_panderm"].to_numpy(float), eps, 1 - eps)) * ckpt_t0["dermlip_panderm"],
            logit(np.clip(d["p_dinov2_vitb14"].to_numpy(float), eps, 1 - eps)) * ckpt_t0["dinov2_vitb14"],
        ])

    # Fit Equal-Logit (primary, OOF-selected) and Val Logistic Stack (secondary comparator) on identical 749 val rows
    X_val_raw = _mat_logits(val_df)
    eq_val_raw = X_val_raw.mean(axis=1)
    t_eq = float(
        minimize_scalar(
            lambda T: float(
                -np.mean(
                    y_val * np.log(np.clip(expit(eq_val_raw / T), 1e-7, 1 - 1e-7))
                    + (1 - y_val) * np.log(1 - np.clip(expit(eq_val_raw / T), 1e-7, 1 - 1e-7))
                )
            ),
            bounds=(0.1, 5.0),
            method="bounded",
        ).x
    )
    # 5-fold patient-grouped stratified OOF comparison on true raw logits (749 val rows) + 746 overlap-free sensitivity
    skf_val = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_eq = np.zeros(len(val_df), dtype=float)
    oof_st = np.zeros(len(val_df), dtype=float)
    for tr_i, va_i in skf_val.split(X_val_raw, y_val, g_val):
        oof_eq[va_i] = X_val_raw[va_i].mean(axis=1)
        lr_cv = LogisticRegression(C=0.5, max_iter=1000).fit(X_val_raw[tr_i], y_val[tr_i])
        oof_st[va_i] = lr_cv.predict_proba(X_val_raw[va_i])[:, 1]
    lr = LogisticRegression(C=0.5, max_iter=1000).fit(X_val_raw, y_val)
    val_oof_comparison = {
        "n_val": int(len(val_df)),
        "equal_logit_oof_auroc": float(roc_auc_score(y_val, oof_eq)),
        "val_stack_oof_auroc": float(roc_auc_score(y_val, oof_st)),
        "val_stack_insample_auroc": float(roc_auc_score(y_val, lr.predict_proba(X_val_raw)[:, 1])),
    }
    # 746-row overlap-free validation sensitivity check (excluding 3 MILK10k DermFM-Zero overlap rows in val)
    val_ov_uids = {"milk10k::IL_6511492", "milk10k::IL_9184351", "milk10k::IL_9554628"}
    m746 = ~val_df["lesion_uid"].astype(str).isin(val_ov_uids).to_numpy()
    eq_v746 = eq_val_raw[m746]
    y_v746 = y_val[m746]
    g_v746 = g_val[m746]
    t_eq_746 = float(
        minimize_scalar(
            lambda T: float(
                -np.mean(
                    y_v746 * np.log(np.clip(expit(eq_v746 / T), 1e-7, 1 - 1e-7))
                    + (1 - y_v746) * np.log(1 - np.clip(expit(eq_v746 / T), 1e-7, 1 - 1e-7))
                )
            ),
            bounds=(0.1, 5.0),
            method="bounded",
        ).x
    )
    oof_eq746 = np.zeros(int(m746.sum()), dtype=float)
    oof_st746 = np.zeros(int(m746.sum()), dtype=float)
    X_v746 = X_val_raw[m746]
    for tr_i, va_i in skf_val.split(X_v746, y_v746, g_v746):
        oof_eq746[va_i] = X_v746[va_i].mean(axis=1)
        lr_cv746 = LogisticRegression(C=0.5, max_iter=1000).fit(X_v746[tr_i], y_v746[tr_i])
        oof_st746[va_i] = lr_cv746.predict_proba(X_v746[va_i])[:, 1]
    val_746_sensitivity = {
        "n_val_clean": int(m746.sum()),
        "excluded_val_overlap_uids": sorted(val_ov_uids),
        "t_eq_746": t_eq_746,
        "delta_t_eq": float(t_eq_746 - t_eq),
        "equal_logit_oof_auroc_746": float(roc_auc_score(y_v746, oof_eq746)),
        "val_stack_oof_auroc_746": float(roc_auc_score(y_v746, oof_st746)),
    }

    for d in (val_df, cal_df, test_df):
        d["p_eq"] = expit(_mat_logits(d).mean(axis=1) / t_eq)
        d["p_stack"] = lr.predict_proba(_mat_logits(d))[:, 1]

    # Export canonical primary Equal-Logit predictions parquet (with DermFM-Zero 512d z_joint for Pillar 3 WCP)
    full_eq = preds["dermfm_zero"].copy()
    for bk in ("dermfm_zero", "dermlip_panderm", "dinov2_vitb14"):
        full_eq = full_eq.merge(
            preds[bk][["lesion_uid", "p_mal"]].rename(columns={"p_mal": f"p_{bk}"}),
            on="lesion_uid",
            how="inner",
        )
    full_eq["p_mal"] = expit(_mat_logits(full_eq).mean(axis=1) / t_eq)
    full_eq = full_eq.drop(columns=["p_dermfm_zero", "p_dermlip_panderm", "p_dinov2_vitb14"])
    full_eq.to_parquet(ROOT / "data/processed/predictions_equal_logit_m749.parquet", index=False)

    # Verify matched-749 calibration across all cohorts for Table 1
    cohorts_mask = {
        "OVERALL": np.ones(len(test_df), dtype=bool),
        "TIER_A_INTERNAL": test_df["source_dataset"].isin(tier_a_ds).to_numpy(),
        "TIER_B_EXTERNAL": test_df["source_dataset"].isin(tier_b_ds).to_numpy(),
        "FST_I_III": test_df["fst_clinician"].isin([1, 2, 3]).to_numpy(),
        "FST_IV_VI": test_df["fst_clinician"].isin([4, 5, 6]).to_numpy(),
        "ACRAL_GLABROUS": (test_df["anatomical_domain"] == "ACRAL_GLABROUS").to_numpy(),
    }

    cal_mel = cal_df[(cal_df["malignancy_binary"] == 1) & (cal_df["dx_11class"] == "mel")]
    all_archives = ["milk10k", "bald", "derm7pt", "pad_ufes_20", "mra_midas", "ddi", "ddi2"]

    table1_matched: dict[str, Any] = {}
    per_archive_site_conformal: dict[str, Any] = {}
    for m_key, col in [
        ("dermfm_zero_m749", "p_dermfm_zero_m749"),
        ("dermlip_panderm_m749", "p_dermlip_panderm_m749"),
        ("dinov2_vitb14_m749", "p_dinov2_vitb14_m749"),
        ("equal_logit_primary", "p_eq"),
        ("val_logistic_stack", "p_stack"),
    ]:
        # Strict per-archive 50% site calibration (M2 fix): each of 7 clinics calibrated strictly on its own
        # local calibration split using exact Vovk quantiles (zero cross-archive pooling, zero pseudo-CV+!).
        site_cals: dict[str, MondrianConformalCalibrator] = {}
        for ds in all_archives:
            csub = cal_df[cal_df["source_dataset"] == ds]
            cm_ds = MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=True)
            cm_ds.fit(
                csub[col].to_numpy(float),
                csub["malignancy_binary"].to_numpy(int),
                [Modality(str(x)) for x in csub["modality"]],
                [AnatomicalDomain(str(x)) for x in csub["anatomical_domain"]],
                _fst_list(csub),
            )
            site_cals[ds] = cm_ds

        q_mel = _vovk_q(1.0 - cal_mel[col].to_numpy(float), 0.05)

        disch0, abst0, disch_fl, abst_fl = [], [], [], []
        for (_, r), fst in zip(test_df.iterrows(), _fst_list(test_df)):
            p = float(r[col])
            ds = str(r["source_dataset"])
            res = site_cals[ds].predict(p, Modality(str(r["modality"])), AnatomicalDomain(str(r["anatomical_domain"])), fst)
            in_mal0 = (1.0 - p) <= res.q_hat_malignant
            in_ben0 = p <= res.q_hat_benign
            disch0.append(in_ben0 and not in_mal0)
            abst0.append((in_ben0 and in_mal0) or (not in_ben0 and not in_mal0))
            in_mal1 = (1.0 - p) <= max(res.q_hat_malignant, q_mel)
            disch_fl.append(in_ben0 and not in_mal1)
            abst_fl.append((in_ben0 and in_mal1) or (not in_ben0 and not in_mal1))

        d0 = np.asarray(disch0, dtype=bool)
        a0 = np.asarray(abst0, dtype=bool)
        d1 = np.asarray(disch_fl, dtype=bool)
        a1 = np.asarray(abst_fl, dtype=bool)
        s_all = test_df[col].to_numpy(float)

        if m_key == "equal_logit_primary":
            for ds in all_archives:
                dm = (test_df["source_dataset"].to_numpy() == ds)
                yd = y_test[dm]
                nm_d, nb_d, nt_d = int((yd == 1).sum()), int((yd == 0).sum()), int(dm.sum())
                fn_d = int(((yd == 1) & d0[dm]).sum())
                tn_d = int(((yd == 0) & d0[dm]).sum())
                per_archive_site_conformal[ds] = {
                    "n_test": nt_d,
                    "n_mal": nm_d,
                    "n_ben": nb_d,
                    "auroc": float(roc_auc_score(yd, s_all[dm])),
                    "sensitivity": float(1.0 - fn_d / max(1, nm_d)),
                    "fn": fn_d,
                    "specificity": float(tn_d / max(1, nb_d)),
                    "tn": tn_d,
                    "abstention_rate": float(a0[dm].mean()),
                    "referral_burden": float((nt_d - fn_d - tn_d) / nt_d),
                }
        g_all = test_df["patient_uid"].astype(str).to_numpy()
        is_mel = (y_test == 1) & (test_df["dx_11class"].astype(str).to_numpy() == "mel")

        c_out: dict[str, Any] = {}
        for ck, cm in cohorts_mask.items():
            yc = y_test[cm]
            sc_arr = s_all[cm]
            gc = g_all[cm]
            ci_lo, ci_hi = _cluster_boot_ci(yc, sc_arr, gc, n_boot=1000, seed=42)
            fn0 = int((d0[cm] & (yc == 1)).sum())
            tn0 = int((d0[cm] & (yc == 0)).sum())
            fn1 = int((d1[cm] & (yc == 1)).sum())
            tn1 = int((d1[cm] & (yc == 0)).sum())
            nm, nb, nt = int((yc == 1).sum()), int((yc == 0).sum()), int(len(yc))
            c_out[ck] = {
                "n": nt,
                "n_mal": nm,
                "n_ben": nb,
                "auroc": float(roc_auc_score(yc, sc_arr)),
                "auroc_ci_low": ci_lo,
                "auroc_ci_high": ci_hi,
                "auprc": float(average_precision_score(yc, sc_arr)),
                "calibration": _cal_metrics(yc, sc_arr),
                "conformal_site_cal": {
                    "sensitivity": float(1.0 - fn0 / nm),
                    "fn": fn0,
                    "specificity": float(tn0 / nb),
                    "tn": tn0,
                    "abstention_rate": float(a0[cm].mean()),
                    "referral_burden": float((nt - fn0 - tn0) / nt),
                },
                "conformal_mel_floor": {
                    "sensitivity": float(1.0 - fn1 / nm),
                    "fn": fn1,
                    "specificity": float(tn1 / nb),
                    "tn": tn1,
                    "abstention_rate": float(a1[cm].mean()),
                    "referral_burden": float((nt - fn1 - tn1) / nt),
                },
            }
        # Stratified melanoma sensitivity
        strat_mel: dict[str, Any] = {}
        for slbl, sm in [
            ("all_melanoma", is_mel),
            ("clinical_only", is_mel & (test_df["modality"].astype(str).str.lower().to_numpy() == "clinical")),
            ("acral", is_mel & (test_df["anatomical_domain"].astype(str).to_numpy() == "ACRAL_GLABROUS")),
            ("fst_iv_vi", is_mel & test_df["fst_clinician"].isin([4, 5, 6]).to_numpy()),
            ("tier_b", is_mel & test_df["source_dataset"].isin(tier_b_ds).to_numpy()),
        ]:
            ns = int(sm.sum())
            strat_mel[slbl] = {
                "n": ns,
                "baseline_detected": int((~d0[sm]).sum()),
                "baseline_sensitivity": float((~d0[sm]).mean()) if ns else None,
                "floor_detected": int((~d1[sm]).sum()),
                "floor_sensitivity": float((~d1[sm]).mean()) if ns else None,
            }
        table1_matched[m_key] = {
            "q_mel_global": float(q_mel),
            "cohorts": c_out,
            "stratified_melanoma": strat_mel,
        }

    # Additional M3 melanoma-floor isolation comparators on primary Equal-Logit:
    # (a) Leak-free Tier-A-only melanoma floor (n=127 Tier-A cal mel., 0 Tier-B mel.)
    # (b) Strict per-archive local melanoma floor (each clinic calibrated strictly on its own cal melanomas; clamps when n_cal_mel < 19)
    cal_mel_ta = cal_mel[cal_mel["source_dataset"].isin(tier_a_ds)]
    q_mel_ta = _vovk_q(1.0 - cal_mel_ta["p_eq"].to_numpy(float), 0.05)
    q_mel_per_arch: dict[str, float] = {}
    n_mel_per_arch: dict[str, int] = {}
    for ds in all_archives:
        sub_m = cal_mel[cal_mel["source_dataset"] == ds]
        n_mel_per_arch[ds] = int(len(sub_m))
        q_mel_per_arch[ds] = _vovk_q(1.0 - sub_m["p_eq"].to_numpy(float), 0.05) if len(sub_m) > 0 else 1.0

    # Re-evaluate Equal-Logit per-archive base calibrators under Tier-A-only floor and strict per-archive floor
    eq_site_cals: dict[str, MondrianConformalCalibrator] = {}
    for ds in all_archives:
        csub = cal_df[cal_df["source_dataset"] == ds]
        cm_ds = MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=True)
        cm_ds.fit(
            csub["p_eq"].to_numpy(float),
            csub["malignancy_binary"].to_numpy(int),
            [Modality(str(x)) for x in csub["modality"]],
            [AnatomicalDomain(str(x)) for x in csub["anatomical_domain"]],
            _fst_list(csub),
        )
        eq_site_cals[ds] = cm_ds

    d_ta_fl, a_ta_fl, d_pa_fl, a_pa_fl = [], [], [], []
    for (_, r), fst in zip(test_df.iterrows(), _fst_list(test_df)):
        ds = str(r["source_dataset"])
        p_val = float(r["p_eq"])
        mod = Modality(str(r["modality"]))
        dom = AnatomicalDomain(str(r["anatomical_domain"]))
        res_b = eq_site_cals[ds].predict(p_val, mod, dom, fst)
        q1_b, q0_b = res_b.q_hat_malignant, res_b.q_hat_benign
        for q_fl_val, d_list, a_list in [(q_mel_ta, d_ta_fl, a_ta_fl), (q_mel_per_arch[ds], d_pa_fl, a_pa_fl)]:
            q1_f = max(q1_b, q_fl_val)
            in_m = (1.0 - p_val) <= q1_f
            in_b = p_val <= q0_b
            d_list.append(bool(in_b and not in_m))
            a_list.append(bool((in_b and in_m) or (not in_b and not in_m)))
    d_ta_fl_a = np.asarray(d_ta_fl, bool)
    a_ta_fl_a = np.asarray(a_ta_fl, bool)
    d_pa_fl_a = np.asarray(d_pa_fl, bool)
    a_pa_fl_a = np.asarray(a_pa_fl, bool)
    is_mel_te = (test_df["malignancy_binary"].to_numpy(int) == 1) & (test_df["dx_11class"].astype(str).to_numpy() == "mel")
    is_tb_te = test_df["source_dataset"].isin(tier_b_ds).to_numpy()

    def _summarize_floor(d_arr: np.ndarray, a_arr: np.ndarray) -> dict[str, Any]:
        fn = int((d_arr & (y_test == 1)).sum())
        tn = int((d_arr & (y_test == 0)).sum())
        nm, nb, nt = int((y_test == 1).sum()), int((y_test == 0).sum()), len(y_test)
        return {
            "overall_sensitivity": float(1.0 - fn / nm),
            "overall_fn": fn,
            "overall_specificity": float(tn / nb),
            "overall_tn": tn,
            "overall_abstention": float(a_arr.mean()),
            "overall_referral_burden": float((nt - fn - tn) / nt),
            "melanoma_all_detected": int((~d_arr[is_mel_te]).sum()),
            "melanoma_all_sensitivity": float((~d_arr[is_mel_te]).mean()),
            "melanoma_tier_b_detected": int((~d_arr[is_mel_te & is_tb_te]).sum()),
            "melanoma_tier_b_sensitivity": float((~d_arr[is_mel_te & is_tb_te]).mean()),
            "tier_b_specificity": float((d_arr[is_tb_te] & (y_test[is_tb_te] == 0)).sum() / (y_test[is_tb_te] == 0).sum()),
        }

    melanoma_floor_isolation_sensitivity = {
        "n_cal_mel_by_archive": n_mel_per_arch,
        "q_mel_per_archive": q_mel_per_arch,
        "tier_a_only_n127": {
            "n_cal_mel": int(len(cal_mel_ta)),
            "q_mel": float(q_mel_ta),
            **_summarize_floor(d_ta_fl_a, a_ta_fl_a),
        },
        "strict_per_archive": _summarize_floor(d_pa_fl_a, a_pa_fl_a),
    }

    # 2. Primary Hypothesis Family A: Equal-Logit vs Standalone DermFM-Zero (DeLong + patient-cluster bootstrap Holm across 6 cohorts)
    g_test = test_df["patient_uid"].astype(str).to_numpy()
    eq_vs_fm_raw_p = {}
    eq_vs_fm_boot_raw_p = {}
    for ck, cm in cohorts_mask.items():
        eq_vs_fm_raw_p[ck] = _delong_two_sample_p(
            y_test[cm],
            test_df.loc[cm, "p_eq"].to_numpy(float),
            test_df.loc[cm, "p_dermfm_zero_m749"].to_numpy(float),
        )
        eq_vs_fm_boot_raw_p[ck] = _cluster_boot_p(
            y_test[cm],
            test_df.loc[cm, "p_eq"].to_numpy(float),
            test_df.loc[cm, "p_dermfm_zero_m749"].to_numpy(float),
            g_test[cm],
            n_boot=2000,
            seed=42,
        )
    eq_vs_fm_holm = _holm_adjust(eq_vs_fm_raw_p)
    eq_vs_fm_boot_holm = _holm_adjust(eq_vs_fm_boot_raw_p)

    # 3. Equal-Logit Prevalence-Adjusted DCA (Unprotected Conformal vs Melanoma-Safe Floor vs Prior-Shifted Risk)
    eq_ov0 = table1_matched["equal_logit_primary"]["cohorts"]["OVERALL"]["conformal_site_cal"]
    eq_ov1 = table1_matched["equal_logit_primary"]["cohorts"]["OVERALL"]["conformal_mel_floor"]
    cal_prev_749 = float(np.mean(y_val))
    p_eq_test = np.clip(test_df["p_eq"].to_numpy(float), eps, 1 - eps)
    dca_eq: dict[str, Any] = {"overall_by_prev": {}, "subgroup_10pct_pt10": {}}
    for plbl, prev in [
        ("2pct", 0.02),
        ("5pct", 0.05),
        ("10pct", 0.10),
        ("20pct", 0.20),
        ("test_50.1pct", float(np.mean(y_test))),
    ]:
        log_shift_cal = float(logit(prev) - logit(cal_prev_749))
        p_adj_cal = expit(logit(p_eq_test) + log_shift_cal)
        log_shift_test = float(logit(prev) - logit(float(np.mean(y_test))))
        p_adj_test = expit(logit(p_eq_test) + log_shift_test)
        row_d: dict[str, Any] = {}
        for pt in (0.05, 0.10, 0.15, 0.20):
            pred_c = p_adj_cal >= pt
            pred_t = p_adj_test >= pt
            row_d[f"pt_{int(pt * 100):02d}"] = {
                "conformal_base_nb": _dca_nb(eq_ov0["sensitivity"], eq_ov0["specificity"], prev, pt),
                "conformal_mel_floor_nb": _dca_nb(eq_ov1["sensitivity"], eq_ov1["specificity"], prev, pt),
                "prior_shift_cal_nb": _dca_nb(float(pred_c[y_test == 1].mean()), float((~pred_c[y_test == 0]).mean()), prev, pt),
                "prior_shift_test_nb": _dca_nb(float(pred_t[y_test == 1].mean()), float((~pred_t[y_test == 0]).mean()), prev, pt),
                "treat_all_nb": _treat_all_nb(prev, pt),
            }
        dca_eq["overall_by_prev"][plbl] = row_d
    for ck in ("TIER_B_EXTERNAL", "FST_IV_VI"):
        c0 = table1_matched["equal_logit_primary"]["cohorts"][ck]["conformal_site_cal"]
        c1 = table1_matched["equal_logit_primary"]["cohorts"][ck]["conformal_mel_floor"]
        dca_eq["subgroup_10pct_pt10"][ck] = {
            "base_nb": _dca_nb(c0["sensitivity"], c0["specificity"], 0.10, 0.10),
            "mel_floor_nb": _dca_nb(c1["sensitivity"], c1["specificity"], 0.10, 0.10),
        }

    # 4. VLM-500 Primary Evaluation with Equal-Logit Reference + Formal Holm-Bonferroni Family-Wise Adjusted P-values
    pool500 = pd.read_parquet(ROOT / "data/processed/vlm500_pool.parquet").copy()
    vpreds = pd.read_parquet(ROOT / "data/processed/vlm500_predictions.parquet").copy()
    eq_map = dict(zip(test_df["lesion_uid"].astype(str), test_df["p_eq"].to_numpy(float)))
    st_map = dict(zip(test_df["lesion_uid"].astype(str), test_df["p_stack"].to_numpy(float)))
    fm_map = dict(zip(test_df["lesion_uid"].astype(str), test_df["p_dermfm_zero_m749"].to_numpy(float)))
    pool500["p_eq"] = [eq_map[str(u)] for u in pool500["lesion_uid"]]
    pool500["p_stack"] = [st_map[str(u)] for u in pool500["lesion_uid"]]
    pool500["p_fm"] = [fm_map[str(u)] for u in pool500["lesion_uid"]]

    # Exact 5-fold patient-grouped STRATIFIED split conformal on VLM-500 (matches evaluate_vlm500.py StratifiedGroupKFold)
    def _cv_split_conformal(scores: np.ndarray, y: np.ndarray, groups: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        fn = tn = abst = 0
        nm = int((y == 1).sum())
        nb = int((y == 0).sum())
        nt = len(y)
        for tr, va in skf.split(scores, y, groups):
            q1 = _vovk_q(1.0 - scores[tr][y[tr] == 1], alpha)
            q0 = _vovk_q(scores[tr][y[tr] == 0], 0.15)
            for sc_v, y_v in zip(scores[va], y[va]):
                in_m = (1.0 - sc_v) <= q1
                in_b = sc_v <= q0
                disch = in_b and not in_m
                is_ab = (in_b and in_m) or (not in_b and not in_m)
                if is_ab:
                    abst += 1
                if y_v == 1 and disch:
                    fn += 1
                elif y_v == 0 and disch:
                    tn += 1
        return {
            "sensitivity": float(1.0 - fn / max(1, nm)),
            "fn": int(fn),
            "specificity": float(tn / max(1, nb)),
            "tn": int(tn),
            "abstention_rate": float(abst / nt),
        }

    # Build score lookup across all 500 lesions
    vlm_models = [
        ("qwen2_5_vl_3b_instruct", "p_logprob"),
        ("qwen2_5_vl_3b_instruct", "p_verbal"),
        ("qwen2_5_vl_7b", "p_logprob"),
        ("qwen2_5_vl_7b", "p_verbal"),
        ("qwen2_5_vl_32b", "p_logprob"),
        ("qwen2_5_vl_32b", "p_verbal"),
        ("medgemma_4b_it", "p_logprob"),
        ("medgemma_4b_it", "p_verbal"),
        ("medgemma_27b_it", "p_logprob"),
        ("medgemma_27b_it", "p_verbal"),
    ]
    score_cols: dict[str, np.ndarray] = {
        "equal_logit_primary": pool500["p_eq"].to_numpy(float),
        "val_logistic_stack": pool500["p_stack"].to_numpy(float),
        "dermfm_zero": pool500["p_fm"].to_numpy(float),
    }
    for tag, col in vlm_models:
        sub = vpreds[vpreds["model_tag"] == tag].set_index("lesion_uid").loc[pool500["lesion_uid"], col].to_numpy(float)
        key = f"{tag}_{'logprob' if col == 'p_logprob' else 'verbal'}"
        score_cols[key] = sub

    # Nested-120 Gemini scores from study_cache
    mp120 = json.loads((ROOT / "data/study_cache/master_pool.json").read_text(encoding="utf-8"))
    uids_120 = {str(c["lesion_uid"]) for c in mp120}
    in_120 = pool500["lesion_uid"].astype(str).isin(uids_120).to_numpy()
    gem_flash = {}
    gem_lite = {}
    for c in mp120:
        uid = str(c["lesion_uid"])
        cid = str(c["case_id"])
        for fn_name, dct in [("ARM2_FRONTIER_VLM.json", gem_flash), ("ARM2_FLASH_LITE_SUPPLEMENTARY.json", gem_lite)]:
            p_f = ROOT / "data/study_cache" / cid / fn_name
            d_f = json.loads(p_f.read_text(encoding="utf-8"))
            conf = float(d_f.get("confidence_pct", 50.0)) / 100.0
            biop = bool(d_f.get("biopsy_recommended", False))
            dct[uid] = conf if biop else (1.0 - conf)

    v500_cohorts = {
        "OVERALL_500": np.ones(len(pool500), dtype=bool),
        "TIER_B_EXTERNAL_303": pool500["source_dataset"].isin(tier_b_ds).to_numpy(),
        "FST_IV_VI_218": pool500["fst_clinician"].isin([4, 5, 6]).to_numpy(),
        "ACRAL_113": (pool500["anatomical_domain"] == "ACRAL_GLABROUS").to_numpy(),
        "NESTED_120": in_120,
    }
    y500 = pool500["malignancy_binary"].to_numpy(int)
    g500 = pool500["patient_uid"].astype(str).to_numpy()

    vlm_equal_ref: dict[str, Any] = {}
    for ck, cm in v500_cohorts.items():
        yc = y500[cm]
        gc = g500[cm]
        ref_s = score_cols["equal_logit_primary"][cm]
        c_dict: dict[str, Any] = {}
        raw_p_family: dict[str, float] = {}
        all_keys = list(score_cols.keys())
        if ck == "NESTED_120":
            sub_uids = pool500.loc[cm, "lesion_uid"].astype(str).tolist()
            gem_s = {
                "gemini_3_5_flash_verbal": np.array([gem_flash[u] for u in sub_uids], dtype=float),
                "gemini_3_5_flash_lite_verbal": np.array([gem_lite[u] for u in sub_uids], dtype=float),
            }
        else:
            gem_s = {}

        for k in all_keys + list(gem_s.keys()):
            s_arr = gem_s[k] if k in gem_s else score_cols[k][cm]
            ci_lo, ci_hi = _cluster_boot_ci(yc, s_arr, gc, n_boot=1000, seed=42)
            p_raw = None if k == "equal_logit_primary" else _delong_two_sample_p(yc, ref_s, s_arr)
            p_boot = None if k == "equal_logit_primary" else _cluster_boot_p(yc, ref_s, s_arr, gc, n_boot=2000, seed=42)
            if p_raw is not None and k not in ("val_logistic_stack", "dermfm_zero"):
                raw_p_family[k] = p_raw
            c_dict[k] = {
                "auroc": float(roc_auc_score(yc, s_arr)),
                "auroc_ci_low": ci_lo,
                "auroc_ci_high": ci_hi,
                "auprc": float(average_precision_score(yc, s_arr)),
                "n_unique_scores": int(len(np.unique(np.round(s_arr, 6)))),
                "delong_p_vs_equal_logit": p_raw,
                "cluster_boot_p_vs_equal_logit": p_boot,
                "cv_split_conformal": _cv_split_conformal(s_arr, yc, gc, alpha=0.05),
            }
        # Holm-Bonferroni adjustment across VLM comparators within each cohort
        holm_p = _holm_adjust(raw_p_family)
        for k, hp in holm_p.items():
            c_dict[k]["holm_p_vs_equal_logit"] = hp
        vlm_equal_ref[ck] = c_dict

    # Separate Holm-Bonferroni families: (a) 5 primary logprob VLMs per cohort (+2 Gemini on Nested-120),
    # and (b) 5 verbalized JSON tie-collapse comparators on OVERALL_500 (DeLong + patient-cluster bootstrap!)
    vlm_logprob5_holm: dict[str, dict[str, float]] = {}
    vlm_logprob5_boot_holm: dict[str, dict[str, float]] = {}
    lp5_keys = [
        "qwen2_5_vl_3b_instruct_logprob",
        "qwen2_5_vl_7b_logprob",
        "qwen2_5_vl_32b_logprob",
        "medgemma_4b_it_logprob",
        "medgemma_27b_it_logprob",
    ]
    vb5_keys = [
        "qwen2_5_vl_3b_instruct_verbal",
        "qwen2_5_vl_7b_verbal",
        "qwen2_5_vl_32b_verbal",
        "medgemma_4b_it_verbal",
        "medgemma_27b_it_verbal",
    ]
    for ck in ("OVERALL_500", "TIER_B_EXTERNAL_303", "FST_IV_VI_218", "ACRAL_113", "NESTED_120"):
        keys_f = lp5_keys + (["gemini_3_5_flash_verbal", "gemini_3_5_flash_lite_verbal"] if ck == "NESTED_120" else [])
        raw_5 = {k: float(vlm_equal_ref[ck][k]["delong_p_vs_equal_logit"]) for k in keys_f}
        boot_5 = {k: float(vlm_equal_ref[ck][k]["cluster_boot_p_vs_equal_logit"]) for k in keys_f}
        vlm_logprob5_holm[ck] = _holm_adjust(raw_5)
        vlm_logprob5_boot_holm[ck] = _holm_adjust(boot_5)
    vlm_verbal5_holm = _holm_adjust({k: float(vlm_equal_ref["OVERALL_500"][k]["delong_p_vs_equal_logit"]) for k in vb5_keys})
    vlm_verbal5_boot_holm = _holm_adjust({k: float(vlm_equal_ref["OVERALL_500"][k]["cluster_boot_p_vs_equal_logit"]) for k in vb5_keys})

    # Single-view dermoscopy-only Equal-Logit sensitivity on VLM-500 (M4 fix) + VLM calibration & 5-vs-6 bounds (D11/M4)
    sv_path = ROOT / "data/processed/vlm500_equal_logit_single_view.parquet"
    single_view_sens: dict[str, Any] = {}
    if sv_path.exists():
        sv_df = pd.read_parquet(sv_path).set_index("lesion_uid").loc[pool500["lesion_uid"]]
        for sn, sm in [
            ("OVERALL_500", np.ones(len(sv_df), bool)),
            ("PAIRED_139", sv_df["modality"].astype(str).str.lower().to_numpy() == "paired"),
            ("TIER_B_EXTERNAL_303", sv_df["source_dataset"].isin(tier_b_ds).to_numpy()),
            ("FST_IV_VI_218", (sv_df["fst_stratum"] == "FST_IV_VI").to_numpy()),
            ("NESTED_120", sv_df["in_gemini120"].to_numpy(bool)),
            ("NESTED_48_PAIRED", sv_df["in_gemini120"].to_numpy(bool) & (sv_df["modality"].astype(str).str.lower().to_numpy() == "paired")),
        ]:
            ys = sv_df.loc[sm, "malignancy_binary"].to_numpy(int)
            single_view_sens[sn] = {
                "dual_view_auroc": float(roc_auc_score(ys, sv_df.loc[sm, "p_eq_dual"])),
                "single_view_auroc": float(roc_auc_score(ys, sv_df.loc[sm, "p_eq_single_view"])),
            }

    vlm_cal_and_bounds: dict[str, Any] = {}
    for tag in ("qwen2_5_vl_3b_instruct", "qwen2_5_vl_7b", "qwen2_5_vl_32b", "medgemma_4b_it", "medgemma_27b_it"):
        sub_v = vpreds[vpreds["model_tag"] == tag].set_index("lesion_uid").loc[pool500["lesion_uid"]]
        p_lp = sub_v["p_logprob"].to_numpy(float)
        py = np.exp(sub_v["logp_yes"].to_numpy(float))
        pn = np.exp(sub_v["logp_no"].to_numpy(float))
        mass = np.clip(py + pn, 0.0, 1.0)
        rem = np.clip(1.0 - mass, 0.0, 1.0)
        p_lo = np.where(y500 == 1, py / np.clip(py + pn + rem, 1e-12, None), (py + rem) / np.clip(py + pn + rem, 1e-12, None))
        p_hi = np.where(y500 == 1, (py + rem) / np.clip(py + pn + rem, 1e-12, None), py / np.clip(py + pn + rem, 1e-12, None))
        cm_v = _cal_metrics(y500, p_lp)
        vlm_cal_and_bounds[tag] = {
            "brier": cm_v["brier"],
            "ece": cm_v["ece"],
            "median_token_mass": float(np.median(mass)),
            "min_token_mass": float(np.min(mass)),
            "adv_auroc_low": float(roc_auc_score(y500, p_lo)),
            "adv_auroc_high": float(roc_auc_score(y500, p_hi)),
        }

    out_payload = {
        "matched_749_val_temperature": matched_val_temp,
        "equal_logit_t_749": t_eq,
        "val_oof_comparison": val_oof_comparison,
        "val_746_overlap_sensitivity": val_746_sensitivity,
        "table1_matched_749": table1_matched,
        "per_archive_site_conformal": per_archive_site_conformal,
        "melanoma_floor_isolation_sensitivity": melanoma_floor_isolation_sensitivity,
        "equal_logit_vs_dermfm_delong_raw_p": eq_vs_fm_raw_p,
        "equal_logit_vs_dermfm_holm_p": eq_vs_fm_holm,
        "equal_logit_vs_dermfm_cluster_boot_raw_p": eq_vs_fm_boot_raw_p,
        "equal_logit_vs_dermfm_cluster_boot_holm_p": eq_vs_fm_boot_holm,
        "equal_logit_dca": dca_eq,
        "vlm500_vs_equal_logit_primary": vlm_equal_ref,
        "vlm500_primary_logprob_holm_p": vlm_logprob5_holm,
        "vlm500_primary_logprob_cluster_boot_holm_p": vlm_logprob5_boot_holm,
        "vlm500_verbal5_holm_p": vlm_verbal5_holm,
        "vlm500_verbal5_cluster_boot_holm_p": vlm_verbal5_boot_holm,
        "vlm500_single_view_equal_logit_sensitivity": single_view_sens,
        "vlm500_logprob_cal_and_token_bounds": vlm_cal_and_bounds,
    }
    stats["option_a_v2_stats"] = out_payload
    STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Print crisp verification summary
    print("=== OPTION A V2 VERIFIED STATS SUMMARY ===")
    for bk, d in matched_val_temp.items():
        print(f"Matched 749 temp {bk}: T0={d['t_ckpt_880']:.4f} -> T*={d['t_matched_749']:.4f} | Overall ECE={d['test_cal_matched_749']['ece']:.4f}, Brier={d['test_cal_matched_749']['brier']:.4f}, CITL={d['test_cal_matched_749']['citl']:+.3f}")
    print(f"\nEqual-Logit (primary, T*={t_eq:.4f}) vs DermFM-Zero Holm P-values:")
    for ck in eq_vs_fm_raw_p:
        print(f"  {ck:18s}: raw P={eq_vs_fm_raw_p[ck]:.4f}, Holm P={eq_vs_fm_holm[ck]:.4f}")
    print("\nEqual-Logit Stratified Melanoma (base -> floor):")
    for slbl, sd in table1_matched["equal_logit_primary"]["stratified_melanoma"].items():
        print(f"  {slbl:15s} (n={sd['n']:3d}): {sd['baseline_detected']}/{sd['n']} ({100*sd['baseline_sensitivity']:.2f}%) -> {sd['floor_detected']}/{sd['n']} ({100*sd['floor_sensitivity']:.2f}%)")
    print("\nEqual-Logit DCA (2%, 5%, 10%, 20%, 50.1% at pt=0.05/0.10/0.20):")
    for plbl in ("2pct", "5pct", "10pct", "20pct", "test_50.1pct"):
        r05 = dca_eq["overall_by_prev"][plbl]["pt_05"]
        r10 = dca_eq["overall_by_prev"][plbl]["pt_10"]
        r20 = dca_eq["overall_by_prev"][plbl]["pt_20"]
        print(f"  {plbl:12s} | pt=0.05: base={r05['conformal_base_nb']:+.4f}, fl={r05['conformal_mel_floor_nb']:+.4f}, calPS={r05['prior_shift_cal_nb']:+.4f}, TA={r05['treat_all_nb']:+.4f}")
        print(f"  {plbl:12s} | pt=0.10: base={r10['conformal_base_nb']:+.4f}, fl={r10['conformal_mel_floor_nb']:+.4f}, calPS={r10['prior_shift_cal_nb']:+.4f}, TA={r10['treat_all_nb']:+.4f}")
    print("  Subgroup 10%/pt0.10:", dca_eq["subgroup_10pct_pt10"])
    print("\nVLM-500 Equal-Logit Primary AUROC + 5-VLM Holm-Bonferroni P:")
    for ck in ("OVERALL_500", "TIER_B_EXTERNAL_303", "FST_IV_VI_218", "ACRAL_113", "NESTED_120"):
        eq_r = vlm_equal_ref[ck]["equal_logit_primary"]
        print(f"  {ck:20s}: Equal-Logit AUROC={eq_r['auroc']:.4f} ({eq_r['auroc_ci_low']:.4f}-{eq_r['auroc_ci_high']:.4f}), Sens={100*eq_r['cv_split_conformal']['sensitivity']:.1f}%, Spec={100*eq_r['cv_split_conformal']['specificity']:.1f}%, Abst={100*eq_r['cv_split_conformal']['abstention_rate']:.1f}%")
        for k, hp in vlm_logprob5_holm[ck].items():
            vr = vlm_equal_ref[ck][k]
            print(f"    vs {k:34s}: AUROC={vr['auroc']:.4f}, raw P={vr['delong_p_vs_equal_logit']:.4f}, Holm P={hp:.4f}")


if __name__ == "__main__":
    main()
