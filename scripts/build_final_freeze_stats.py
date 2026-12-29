#!/usr/bin/env python3
"""Unified Single-Source-of-Truth Local Pipeline (npj Digital Medicine Final Lock).

Zero imports from legacy scripts (e.g., compute_draft25_audits.py).
Enforces every locked npj Digital Medicine invariant:
  1. Canonical stratum key via backend.core.schemas.build_conformal_stratum_key(...,
     fst_stratified_dermoscopy_enabled=False) everywhere; zero modality string mismatches.
  2. Identical overlap-free biopsy-proven validation temperature scaling (n=746 binary / n=744 11-class)
     across ALL 5 encoder arms (Co-trained v2, Arm 0 Pure Binary, Arm 1 Binary+Concepts,
     Arm 2 Melanoma-Upweighted Binary w=10, Arm 3 Biopsy-Only Head-11), explicitly reporting
     unweighted Head-11 P_11(mal) melanoma-vs-benign dilution alongside binary & raw l_mel.
  3. Unified per-archive Cluster-Max 2x2 factorial CRC sweep (fst_stratified_dermoscopy_enabled=False)
     including non-melanoma cancer sensitivity, 95% CIs, AK=1/AK=0 harmonized endpoints, and
     unified Cluster-Max DCA (Overall + External Tier-B separately).
  4. Out-of-sample val (n=746) 1-parameter temperature AND 2-parameter Platt LS-CP recalibration
     (never src_cal!), Kish ESS, exact val/src_cal clinical counts, plus clean MRA-MIDAS Paired
     concept-shift control (n_ben=241).
  5. 100% Head-11 provenance across ALL Pillar 2 shift analyses with true per-Mondrian-stratum
     alpha_{t,g} in run_dr_aci_simulation (reporting both alpha_freeze_frac_mean and q1_freeze_frac_mean),
     modality-pooled clinical init control on FST IV-VI (n_mal=147), and Head-11 8-variant 10%-audit
     ACI ablation for Suppl. Table 4c.
  6. Primary p_mal11_ak1 per-archive Mondrian Cluster-Max VLM-500 abstention zone (n=237, exact m=18
     adjudicators, zero duplicate lora_mg4_orig448) with dynamic n_holm_better / n_holm_worse.
  7. Two unifying Main-Text zero-GPU analyses:
     - 2x2 Modality x Pathology Ontology FST IV-VI decomposition,
     - VLM Mel-vs-Benign & KC-vs-Benign breakdown with 2,000-resample cluster-bootstrap 95% CIs.
  8. Quarantined Supplementary diagnostics: cos(w_c, w_mal) on frozen v2_*.pt + nonlinear MLP/RBF-SVM
     binary probe on frozen co-trained v2 z_joint (honestly labeled!), 3-archive explicit-ID check,
     cached Tier-A metadata-masking check, Llama Yes/No probability mass, Head-11 per-archive triage
     (Suppl. Table 2a), and top-level bootstrap_resamples=2000.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, softmax
from scipy.stats import beta as beta_dist
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from backend.core.schemas import (
    AnatomicalDomain,
    DX11Class,
    Modality,
    build_conformal_stratum_key,
    derive_fst_stratum,
)
from backend.models.dual_stream import DX11_ORDER, MALIGNANT_11_INDICES
from backend.services.shift_conformal import (
    _modality_onehot,
    evaluate_wcp_on_target,
    run_dr_aci_simulation,
    run_online_aci_simulation,
    weighted_conformal_quantile,
)
from scripts.compute_natcomm_phase1 import (
    _eval_lowshot_harmonized,
    _eval_nexcp_harmonized,
    _holm_adjust,
    _mlls_em_prior,
    _severity_crc_q1,
)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FF_DIR = PROC / "final_freeze_outputs"
P2_DIR = PROC / "natcomm_phase2_outputs"

TIER_A_DS = {"milk10k", "bald", "derm7pt", "pad_ufes_20"}
TIER_B_DS = {"mra_midas", "ddi", "ddi2"}
ALL_DS = ("milk10k", "bald", "derm7pt", "pad_ufes_20", "mra_midas", "ddi", "ddi2")
EXPLICIT_PID_DS = {"pad_ufes_20", "mra_midas", "ddi2"}
BACKBONES = ["dermfm_zero", "dermlip_panderm", "dinov2_vitb14"]
VAL_OVERLAP_UIDS = {"milk10k::IL_6511492", "milk10k::IL_9184351", "milk10k::IL_9554628"}


def _canonical_stratum_key(row: Any) -> str:
    """Single canonical Mondrian stratum key (fst_stratified_dermoscopy_enabled=False)."""
    fc = getattr(row, "fst_clinician", None)
    fst = derive_fst_stratum(int(fc) if (fc is not None and pd.notna(fc)) else None)
    return build_conformal_stratum_key(
        modality=Modality(str(row.modality)),
        anatomical_domain=AnatomicalDomain(str(row.anatomical_domain)),
        fst_stratum=fst,
        fst_stratified_dermoscopy_enabled=False,
    )


def _fit_temp_1d(logits: np.ndarray, y: np.ndarray) -> float:
    def _nll(t: float) -> float:
        p = np.clip(expit(logits / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    return float(minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded").x)


def _fit_platt_2d(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    def _nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        q = np.clip(expit(a * logits + b), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

    res = minimize(_nll, x0=np.array([1.0, 0.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def _clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n <= 0:
        return [float("nan"), float("nan")]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [lo, hi]


def _fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(np.sum(y == 1))
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = rankdata(s)
    return float((np.sum(ranks[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _cluster_boot_ci(
    y: np.ndarray,
    s: np.ndarray,
    pids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(pids, return_inverse=True)
    n_g = len(uniq)
    pos_by_g = [np.where(inv == g)[0] for g in range(n_g)]
    aucs: list[float] = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([pos_by_g[g] for g in draw])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        aucs.append(_fast_auc(yb, s[idx]))
    if not aucs:
        a = _fast_auc(y, s)
        return a, a
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def _paired_cluster_boot(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    pids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Primary two-sided patient-cluster bootstrap paired AUROC test (s_a - s_b)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(pids, return_inverse=True)
    n_g = len(uniq)
    pos_by_g = [np.where(inv == g)[0] for g in range(n_g)]
    auc_a = _fast_auc(y, s_a)
    auc_b = _fast_auc(y, s_b)
    obs_diff = auc_a - auc_b
    diffs: list[float] = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([pos_by_g[g] for g in draw])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        diffs.append(_fast_auc(yb, s_a[idx]) - _fast_auc(yb, s_b[idx]))
    arr = np.asarray(diffs, dtype=np.float64)
    p_ge = float((np.sum(arr >= 0.0) + 1) / (len(arr) + 1))
    p_le = float((np.sum(arr <= 0.0) + 1) / (len(arr) + 1))
    p_two = float(min(1.0, 2.0 * min(p_ge, p_le)))
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "delta": obs_diff,
        "delta_ci_lo": float(np.percentile(arr, 2.5)),
        "delta_ci_hi": float(np.percentile(arr, 97.5)),
        "boot_p": p_two,
    }


def _vovk_q(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0 or alpha <= 0.0:
        return 1.0
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return 1.0
    return float(np.sort(scores)[k - 1])


def _build_per_archive_calibrator(
    cal_df: pd.DataFrame,
    score_col: str,
    y_col: str = "malignancy_binary",
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.15,
) -> dict[str, dict[str, Any]]:
    """Build exact per-archive Vovk conformal quantiles (canonical fst_derm=False)."""
    cals: dict[str, dict[str, Any]] = {}
    for ds, g in cal_df.groupby("source_dataset"):
        cals[str(ds)] = {}
        buckets: dict[str, tuple[list[float], list[float]]] = {}
        for r in g.itertuples(index=False):
            bk = _canonical_stratum_key(r)
            s = float(getattr(r, score_col))
            y = int(getattr(r, y_col))
            buckets.setdefault(bk, ([], []))
            if y == 1:
                buckets[bk][0].append(1.0 - s)
            else:
                buckets[bk][1].append(s)
        for bk, (sm, sb) in buckets.items():
            sm_arr = np.asarray(sm, dtype=np.float64)
            sb_arr = np.asarray(sb, dtype=np.float64)
            cals[str(ds)][bk] = {
                "q1": _vovk_q(sm_arr, alpha_fn),
                "q0": _vovk_q(sb_arr, alpha_fp),
                "n_mal": len(sm_arr),
                "n_ben": len(sb_arr),
            }
    return cals


def _eval_per_archive_site_cal(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    score_col: str,
    y_col: str = "malignancy_binary",
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.15,
) -> dict[str, Any]:
    """Compute complete per-archive site-calibrated triage across 6 cohorts AND all 7 individual archives."""
    cals = _build_per_archive_calibrator(cal_df, score_col, y_col=y_col, alpha_fn=alpha_fn, alpha_fp=alpha_fp)
    refs = np.zeros(len(test_df), dtype=int)
    absts = np.zeros(len(test_df), dtype=int)
    for i, r in enumerate(test_df.itertuples(index=False)):
        ds = str(r.source_dataset)
        bk = _canonical_stratum_key(r)
        s = float(getattr(r, score_col))
        entry = cals.get(ds, {}).get(bk)
        if entry is None:
            mod_prefix = f"{str(r.modality).upper()}|"
            cands = [v for k_b, v in cals.get(ds, {}).items() if k_b.startswith(mod_prefix)]
            if cands:
                q1 = max(v["q1"] for v in cands)
                q0 = max(v["q0"] for v in cands)
            else:
                q1, q0 = 1.0, 1.0
        else:
            q1, q0 = entry["q1"], entry["q0"]
        in_m = (1.0 - s) <= q1
        in_b = s <= q0
        refs[i] = 0 if (in_b and not in_m) else 1
        absts[i] = 1 if (in_b == in_m) else 0

    y = test_df[y_col].to_numpy(int)
    scores = test_df[score_col].to_numpy(float)
    pids = test_df["patient_uid"].astype(str).to_numpy()

    def _summarize(m: np.ndarray) -> dict[str, Any]:
        ym, rm, am = y[m], refs[m], absts[m]
        n_mal = int((ym == 1).sum())
        n_ben = int((ym == 0).sum())
        tp = int(((ym == 1) & (rm == 1)).sum())
        fn = int(((ym == 1) & (rm == 0)).sum())
        tn = int(((ym == 0) & (rm == 0)).sum())
        out_m: dict[str, Any] = {
            "n": int(m.sum()),
            "n_mal": n_mal,
            "n_ben": n_ben,
            "sens": float(tp / max(1, n_mal)),
            "sens_ci": _clopper_pearson(tp, n_mal),
            "fn": fn,
            "spec": float(tn / max(1, n_ben)),
            "spec_ci": _clopper_pearson(tn, n_ben),
            "tn": tn,
            "abst": float(am.mean()),
            "rb": float(rm.mean()),
        }
        if n_mal > 0 and n_ben > 0:
            out_m["auroc"] = float(roc_auc_score(ym, scores[m]))
            out_m["auroc_ci"] = list(_cluster_boot_ci(ym, scores[m], pids[m], n_boot=2000, seed=42))
        return out_m

    cohort_masks = {
        "OVERALL": np.ones(len(test_df), dtype=bool),
        "TIER_A_INTERNAL": test_df["source_dataset"].isin(TIER_A_DS).to_numpy(),
        "TIER_B_EXTERNAL": test_df["source_dataset"].isin(TIER_B_DS).to_numpy(),
        "FST_I_III": test_df["fst_clinician"].isin([1, 2, 3]).to_numpy(),
        "FST_IV_VI": test_df["fst_clinician"].isin([4, 5, 6]).to_numpy(),
        "ACRAL_GLABROUS": (test_df["anatomical_domain"].astype(str) == "ACRAL_GLABROUS").to_numpy(),
    }
    cohorts_out = {ck: _summarize(m) for ck, m in cohort_masks.items()}
    by_archive = {
        ds: _summarize((test_df["source_dataset"].astype(str) == ds).to_numpy())
        for ds in ALL_DS
    }
    return {"cohorts": cohorts_out, "by_archive": by_archive}


def _eval_unified_crc_and_dca(cal_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    """Unified per-archive 2x2 factorial CRC sweep + Cluster-Max DCA (canonical fst_derm=False)."""

    def _run_per_archive(
        score_col: str,
        y_col: str,
        w_mel: float = 1.0,
        alpha_fn: float = 0.05,
        alpha_fp: float = 0.15,
        cluster_mode: str = "cluster_max",
    ) -> dict[str, Any]:
        disch_all = np.zeros(len(test_df), dtype=bool)
        abst_all = np.zeros(len(test_df), dtype=bool)
        clamped_all = np.zeros(len(test_df), dtype=bool)

        for ds in ALL_DS:
            c_ds = cal_df[cal_df["source_dataset"] == ds]
            t_mask = (test_df["source_dataset"] == ds).to_numpy()
            t_ds = test_df[t_mask]
            q1_map: dict[str, float] = {}
            q0_map: dict[str, float] = {}
            for sk, grp in c_ds.groupby("stratum_key"):
                m_grp = grp[grp[y_col] == 1]
                b_grp = grp[grp[y_col] == 0]
                if cluster_mode == "lesion":
                    s_m = 1.0 - m_grp[score_col].to_numpy(float)
                    is_mel = (m_grp["dx_11class"].fillna("").astype(str).str.lower() == "mel").to_numpy()
                    s_b = b_grp[score_col].to_numpy(float)
                elif cluster_mode == "cluster_max":
                    if len(m_grp):
                        tmp_m = m_grp.assign(
                            _s=1.0 - m_grp[score_col].to_numpy(float),
                            _mel=(m_grp["dx_11class"].fillna("").astype(str).str.lower() == "mel"),
                        )
                        pm = tmp_m.groupby("patient_uid").agg(_s=("_s", "max"), _mel=("_mel", "any"))
                        s_m = pm["_s"].to_numpy(float)
                        is_mel = pm["_mel"].to_numpy(bool)
                    else:
                        s_m, is_mel = np.array([]), np.array([], dtype=bool)
                    s_b = b_grp.groupby("patient_uid")[score_col].max().to_numpy(float) if len(b_grp) else np.array([])
                else:
                    raise ValueError(cluster_mode)

                q1_map[str(sk)] = _severity_crc_q1(s_m, is_mel, alpha_fn, w_mel)
                q0_map[str(sk)] = _vovk_q(s_b, alpha_fp)

            p_t = t_ds[score_col].to_numpy(float)
            sk_t = t_ds["stratum_key"].tolist()
            q1_t = np.array([q1_map.get(sk, 1.0) for sk in sk_t], dtype=float)
            q0_t = np.array([q0_map.get(sk, 1.0) for sk in sk_t], dtype=float)
            in_m = (1.0 - p_t) <= q1_t
            in_b = p_t <= q0_t
            disch_all[t_mask] = in_b & (~in_m)
            abst_all[t_mask] = (in_b & in_m) | ((~in_b) & (~in_m))
            clamped_all[t_mask] = q1_t >= 1.0 - 1e-12

        y_t = test_df[y_col].to_numpy(int)
        pids_t = test_df["patient_uid"].astype(str).to_numpy()
        dx_t = test_df["dx_11class"].fillna("").astype(str).str.lower().to_numpy()
        is_mel_t = (dx_t == "mel")
        is_nonmel_mal_t = (y_t == 1) & (~is_mel_t)
        is_tb = test_df["source_dataset"].isin(TIER_B_DS).to_numpy()
        is_clin = (test_df["modality"].astype(str).str.upper() == "CLINICAL").to_numpy()
        is_f46 = test_df["fst_clinician"].isin([4, 5, 6]).to_numpy()
        is_acr = (test_df["anatomical_domain"].astype(str) == "ACRAL_GLABROUS").to_numpy()
        is_exp_pid = test_df["source_dataset"].isin(EXPLICIT_PID_DS).to_numpy()

        def _m(mask: np.ndarray) -> dict[str, Any]:
            ym = y_t[mask]
            dm = disch_all[mask]
            am = abst_all[mask]
            cm = clamped_all[mask]
            pm = pids_t[mask]
            nmm = is_nonmel_mal_t[mask]
            fn = int(((ym == 1) & dm).sum())
            tn = int(((ym == 0) & dm).sum())
            nm = int((ym == 1).sum())
            nb = int((ym == 0).sum())
            tp = nm - fn
            nm_fn = int((nmm & dm).sum())
            nm_tot = int(nmm.sum())
            mal_sub = pd.DataFrame({"pid": pm[ym == 1], "missed": dm[ym == 1]})
            if len(mal_sub):
                pat_miss = mal_sub.groupby("pid")["missed"].any()
                p_fn = int(pat_miss.sum())
                p_nm = int(len(pat_miss))
                p_sens = float(1.0 - p_fn / p_nm)
            else:
                p_fn, p_nm, p_sens = 0, 0, float("nan")
            return {
                "n": int(mask.sum()),
                "n_mal": nm,
                "n_ben": nb,
                "sens": float(tp / max(1, nm)),
                "sens_ci": _clopper_pearson(tp, nm),
                "fn": fn,
                "patient_sens": p_sens,
                "patient_fn": p_fn,
                "patient_n_mal": p_nm,
                "nonmel_mal_sens": float(1.0 - nm_fn / max(1, nm_tot)),
                "nonmel_mal_fn": nm_fn,
                "nonmel_mal_n": nm_tot,
                "spec": float(tn / max(1, nb)),
                "spec_ci": _clopper_pearson(tn, nb),
                "tn": tn,
                "abst": float(am.mean()),
                "rb": float(1.0 - (fn + tn) / max(1, len(ym))),
                "clamped_frac": float(cm.mean()),
            }

        mel_fn_all = int((is_mel_t & disch_all).sum())
        mel_n_all = int(is_mel_t.sum())
        mel_fn_tb = int((is_mel_t & is_tb & disch_all).sum())
        mel_n_tb = int((is_mel_t & is_tb).sum())
        mel_fn_clin = int((is_mel_t & is_clin & disch_all).sum())
        mel_n_clin = int((is_mel_t & is_clin).sum())
        mel_fn_f46 = int((is_mel_t & is_f46 & disch_all).sum())
        mel_n_f46 = int((is_mel_t & is_f46).sum())
        mel_fn_acr = int((is_mel_t & is_acr & disch_all).sum())
        mel_n_acr = int((is_mel_t & is_acr).sum())
        mel_pat_df = pd.DataFrame({"pid": pids_t[is_mel_t], "missed": disch_all[is_mel_t]})
        mel_pat_miss = mel_pat_df.groupby("pid")["missed"].any()

        return {
            "overall": _m(np.ones(len(test_df), dtype=bool)),
            "tier_a": _m(~is_tb),
            "tier_b": _m(is_tb),
            "clinical_only": _m(is_clin),
            "fst_iv_vi": _m(is_f46),
            "acral": _m(is_acr),
            "explicit_pid_3arch": _m(is_exp_pid),
            "melanoma": {
                "all_sens": float(1.0 - mel_fn_all / max(1, mel_n_all)),
                "all_ci": _clopper_pearson(mel_n_all - mel_fn_all, mel_n_all),
                "all_fn": mel_fn_all,
                "all_n": mel_n_all,
                "patient_all_sens": float(1.0 - int(mel_pat_miss.sum()) / max(1, len(mel_pat_miss))),
                "patient_all_fn": int(mel_pat_miss.sum()),
                "patient_all_n": int(len(mel_pat_miss)),
                "tier_b_sens": float(1.0 - mel_fn_tb / max(1, mel_n_tb)),
                "tier_b_ci": _clopper_pearson(mel_n_tb - mel_fn_tb, mel_n_tb),
                "tier_b_fn": mel_fn_tb,
                "tier_b_n": mel_n_tb,
                "clinical_sens": float(1.0 - mel_fn_clin / max(1, mel_n_clin)),
                "clinical_fn": mel_fn_clin,
                "clinical_n": mel_n_clin,
                "fst_iv_vi_sens": float(1.0 - mel_fn_f46 / max(1, mel_n_f46)),
                "fst_iv_vi_fn": mel_fn_f46,
                "fst_iv_vi_n": mel_n_f46,
                "acral_sens": float(1.0 - mel_fn_acr / max(1, mel_n_acr)),
                "acral_fn": mel_fn_acr,
                "acral_n": mel_n_acr,
            },
        }

    sweep = {}
    for label, scol, w_mel in [
        ("binary_base", "p_mal", 1.0),
        ("binary_w5", "p_mal", 5.0),
        ("binary_w10", "p_mal", 10.0),
        ("head11_rho1_w1", "r_rho1_ak1", 1.0),
        ("head11_rho10_w1", "r_rho10_ak1", 1.0),
        ("head11_rho3_w5", "r_rho3_ak1", 5.0),
        ("head11_rho5_w5", "r_rho5_ak1", 5.0),
        ("head11_rho10_w10", "r_rho10_ak1", 10.0),
        ("head11_rho20_w10", "r_rho20_ak1", 10.0),
    ]:
        sweep[label] = {
            "lesion": _run_per_archive(scol, "y_native", w_mel=w_mel, cluster_mode="lesion"),
            "cluster_max": _run_per_archive(scol, "y_native", w_mel=w_mel, cluster_mode="cluster_max"),
        }

    harmonized = {
        "ak1_binary_base": _run_per_archive("p_mal", "y_ak1", w_mel=1.0, cluster_mode="cluster_max"),
        "ak1_crc_rho10_w10": _run_per_archive("r_rho10_ak1", "y_ak1", w_mel=10.0, cluster_mode="cluster_max"),
        "ak0_binary_base": _run_per_archive("p_mal", "y_ak0", w_mel=1.0, cluster_mode="cluster_max"),
        "ak0_crc_rho10_w10": _run_per_archive("r_rho10_ak0", "y_ak0", w_mel=10.0, cluster_mode="cluster_max"),
    }

    # Unified Cluster-Max DCA (Overall AND External Tier-B separately, canonical fst_derm=False)
    def _nb(prev: float, sens: float, spec: float, pt: float) -> float:
        return float(prev * sens - (1.0 - prev) * (1.0 - spec) * (pt / (1.0 - pt)))

    base_cm = sweep["binary_base"]["cluster_max"]
    crc_cm = sweep["head11_rho10_w10"]["cluster_max"]
    dca_out: dict[str, Any] = {"fst_stratified_dermoscopy_enabled": False}
    for cohort_k in ("overall", "tier_b"):
        b_c = base_cm[cohort_k]
        c_c = crc_cm[cohort_k]
        dca_c: dict[str, Any] = {
            "base_sens": b_c["sens"],
            "base_spec": b_c["spec"],
            "crc_sens": c_c["sens"],
            "crc_spec": c_c["spec"],
            "by_prevalence": {},
        }
        for prev in (0.02, 0.10, 0.20, 0.30):
            pkey = f"{int(round(100 * prev))}pct"
            dca_c["by_prevalence"][pkey] = {}
            for pt in (0.02, 0.05, 0.10, 0.15, 0.20):
                odds = pt / (1.0 - pt)
                ta = float(prev - (1.0 - prev) * odds)
                nb_b = _nb(prev, b_c["sens"], b_c["spec"], pt)
                nb_c = _nb(prev, c_c["sens"], c_c["spec"], pt)
                dca_c["by_prevalence"][pkey][f"pt_{int(round(100 * pt)):02d}"] = {
                    "treat_all_nb": ta,
                    "base_nb": nb_b,
                    "crc_nb": nb_c,
                    "base_vs_treat_all": float(nb_b - ta),
                    "crc_vs_treat_all": float(nb_c - ta),
                    "breakeven_spec_base": float(1.0 - (prev * b_c["sens"]) / ((1.0 - prev) * odds)),
                    "breakeven_spec_crc": float(1.0 - (prev * c_c["sens"]) / ((1.0 - prev) * odds)),
                }
        dca_out[cohort_k] = dca_c

    return {
        "fst_stratified_dermoscopy_enabled": False,
        "per_archive_crc_sweep": sweep,
        "crc_harmonized_endpoints": harmonized,
        "cluster_max_dca": dca_out,
    }


def _eval_exact_dunn_100draw(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    score_col: str,
    w_mel: float = 1.0,
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.15,
    n_draws: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact Dunn et al. (2023) 100-draw evaluation: 1 lesion per cal patient AND 1 lesion per test patient."""
    rng = np.random.default_rng(seed)
    cal_by_pid = [g.index.to_numpy() for _, g in cal_df.groupby("patient_uid")]
    test_by_pid = [g.index.to_numpy() for _, g in test_df.groupby("patient_uid")]

    sens_l, spec_l, tb_spec_l, mel_l, tb_mel_l = [], [], [], [], []
    for _ in range(n_draws):
        c_idx = np.array([rng.choice(arr) for arr in cal_by_pid])
        t_idx = np.array([rng.choice(arr) for arr in test_by_pid])
        c_sub = cal_df.loc[c_idx]
        t_sub = test_df.loc[t_idx]

        q_map: dict[tuple[str, str], tuple[float, float]] = {}
        for (ds, bk), g in c_sub.groupby(["source_dataset", "stratum_key"]):
            mal_g = g[g["malignancy_binary"] == 1]
            ben_g = g[g["malignancy_binary"] == 0]
            sm = 1.0 - mal_g[score_col].to_numpy(float)
            is_mel = (mal_g["dx_11class"].fillna("").astype(str).str.lower() == "mel").to_numpy()
            q1 = _severity_crc_q1(sm, is_mel, alpha_sev=alpha_fn, w_mel=float(w_mel)) if w_mel > 1.0 else _vovk_q(sm, alpha_fn)
            sb = ben_g[score_col].to_numpy(float)
            q0 = _vovk_q(sb, alpha_fp)
            q_map[(str(ds), str(bk))] = (q1, q0)

        refs = np.zeros(len(t_sub), dtype=int)
        for i, r in enumerate(t_sub.itertuples(index=False)):
            q1, q0 = q_map.get((str(r.source_dataset), str(r.stratum_key)), (1.0, 1.0))
            s = float(getattr(r, score_col))
            in_m = (1.0 - s) <= q1
            in_b = s <= q0
            refs[i] = 0 if (in_b and not in_m) else 1

        yt = t_sub["malignancy_binary"].to_numpy(int)
        is_tb = t_sub["source_dataset"].isin(TIER_B_DS).to_numpy()
        is_mel_t = (t_sub["dx_11class"].fillna("").astype(str).str.lower() == "mel").to_numpy()
        sens_l.append(float(refs[yt == 1].mean()))
        spec_l.append(float((refs[yt == 0] == 0).mean()))
        tb_spec_l.append(float((refs[(yt == 0) & is_tb] == 0).mean()))
        if is_mel_t.sum() > 0:
            mel_l.append(float(refs[is_mel_t].mean()))
        if (is_mel_t & is_tb).sum() > 0:
            tb_mel_l.append(float(refs[is_mel_t & is_tb].mean()))

    return {
        "n_draws": n_draws,
        "cal_patients": len(cal_by_pid),
        "test_patients": len(test_by_pid),
        "exchangeability_mode": "1_lesion_per_cal_patient_AND_1_lesion_per_test_patient",
        "sens_mean": float(np.mean(sens_l)),
        "sens_sd": float(np.std(sens_l, ddof=1)),
        "spec_mean": float(np.mean(spec_l)),
        "spec_sd": float(np.std(spec_l, ddof=1)),
        "tb_spec_mean": float(np.mean(tb_spec_l)),
        "tb_spec_sd": float(np.std(tb_spec_l, ddof=1)),
        "mel_sens_mean": float(np.mean(mel_l)),
        "mel_sens_sd": float(np.std(mel_l, ddof=1)),
        "tb_mel_sens_mean": float(np.mean(tb_mel_l)),
        "tb_mel_sens_sd": float(np.std(tb_mel_l, ddof=1)),
    }


def _eval_head11_lowdim_wcp(
    h11_df: pd.DataFrame,
    src_cal: pd.DataFrame,
    tb_all: pd.DataFrame,
) -> dict[str, Any]:
    """Compute ALL 515-D WCP (separate DDI & DDI-2!) & low-dim WCP strictly on Head-11 P_11(mal)."""
    dfm = pd.read_parquet(PROC / "predictions_dermfm_zero.parquet").set_index("lesion_uid")

    def _prep_h11(sub: pd.DataFrame) -> pd.DataFrame:
        out = sub.copy()
        out["p_mal"] = out["p_mal11_ak1"].to_numpy(float)
        out["z_joint"] = list(dfm.loc[out["lesion_uid"].astype(str), "z_joint"].to_numpy())
        return out

    in_scope = (h11_df["biopsy_proven"] == True) & (h11_df["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    ta_cal_h11 = _prep_h11(src_cal)
    ta_test_h11 = _prep_h11(h11_df[(h11_df["split"] == "test") & (h11_df["source_dataset"].isin(TIER_A_DS)) & in_scope])
    milk_cal_h11 = _prep_h11(src_cal[src_cal["source_dataset"] == "milk10k"])
    d7_all_h11 = _prep_h11(h11_df[(h11_df["source_dataset"] == "derm7pt") & (h11_df["split"].isin(["cal", "test"])) & in_scope])
    tb_h11 = _prep_h11(tb_all)

    t2b_targets = {
        "TIER_A_IID_CTRL": (ta_cal_h11, ta_test_h11),
        "MILK10K_TO_DERM7PT": (milk_cal_h11, d7_all_h11),
        "MRA_MIDAS": (ta_cal_h11, tb_h11[tb_h11["source_dataset"] == "mra_midas"]),
        "TIER_B_POOLED": (ta_cal_h11, tb_h11),
        "DDI": (ta_cal_h11, tb_h11[tb_h11["source_dataset"] == "ddi"]),
        "DDI2": (ta_cal_h11, tb_h11[tb_h11["source_dataset"] == "ddi2"]),
        "FST_IV_VI": (ta_cal_h11, tb_h11[tb_h11["fst_clinician"].isin([4, 5, 6])]),
    }
    table2b_h11: dict[str, Any] = {"provenance": "head11", "feature_dim": 515, "rows": {}}
    for k, (sc_df, tg_df) in t2b_targets.items():
        table2b_h11["rows"][k] = evaluate_wcp_on_target(sc_df, tg_df, c_reg=0.5, alpha_fn=0.05, alpha_fp=0.15)
    table2b_h11["mra_c_sweep"] = {
        str(c): evaluate_wcp_on_target(ta_cal_h11, tb_h11[tb_h11["source_dataset"] == "mra_midas"], c_reg=c, alpha_fn=0.05, alpha_fp=0.15)
        for c in (0.1, 0.5, 1.0, 5.0)
    }

    def _run_lowdim_wcp(
        sc_df: pd.DataFrame,
        tg_df: pd.DataFrame,
        mode: str,
        c_reg: float = 0.5,
    ) -> dict[str, Any]:
        """5-fold patient-grouped cross-fitted low-dim WCP strictly on Head-11 p_mal (canonical _modality_onehot)."""
        z_s = np.stack(sc_df["z_joint"].to_numpy(), axis=0).astype(np.float64)
        z_t = np.stack(tg_df["z_joint"].to_numpy(), axis=0).astype(np.float64)
        ms = _modality_onehot(sc_df["modality"].astype(str).tolist())
        mt = _modality_onehot(tg_df["modality"].astype(str).tolist())

        if mode == "pca16_mod":
            X_raw = np.vstack([z_s, z_t])
            M_all = np.vstack([ms, mt])
        elif mode in ("h11_3logits_mod", "h11_3logits_clin"):
            cols_3 = [f"logit11_mal_{b}" for b in BACKBONES]
            ls = sc_df[cols_3].to_numpy(float)
            lt = tg_df[cols_3].to_numpy(float)
            X_raw = np.vstack([ls, lt])
            M_all = np.vstack([ms, mt]) if mode == "h11_3logits_mod" else np.zeros((len(X_raw), 0))
        else:
            raise ValueError(mode)

        y_dom = np.concatenate([np.zeros(len(sc_df), dtype=int), np.ones(len(tg_df), dtype=int)])
        pids_dom = np.concatenate([sc_df["patient_uid"].astype(str).to_numpy(), tg_df["patient_uid"].astype(str).to_numpy()])
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        oof_p = np.zeros(len(y_dom), dtype=np.float64)
        for tr_i, va_i in sgkf.split(X_raw, y_dom, groups=pids_dom):
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(X_raw[tr_i])
            Xva = scaler.transform(X_raw[va_i])
            if mode == "pca16_mod":
                pca = PCA(n_components=16, random_state=42)
                Xtr = np.hstack([pca.fit_transform(Xtr), M_all[tr_i]])
                Xva = np.hstack([pca.transform(Xva), M_all[va_i]])
            elif M_all.shape[1] > 0:
                Xtr = np.hstack([Xtr, M_all[tr_i]])
                Xva = np.hstack([Xva, M_all[va_i]])
            clf = LogisticRegression(C=c_reg, max_iter=1000, random_state=42)
            clf.fit(Xtr, y_dom[tr_i])
            oof_p[va_i] = clf.predict_proba(Xva)[:, 1]

        dom_auc = float(roc_auc_score(y_dom, oof_p))
        pi_t = float(len(tg_df) / len(y_dom))
        odds_scale = (1.0 - pi_t) / max(pi_t, 1e-9)
        p_clip = np.clip(oof_p, 1e-5, 1.0 - 1e-5)
        w_all = (p_clip / (1.0 - p_clip)) * odds_scale
        lo, hi = np.percentile(w_all, [1.0, 99.0])
        w_all = np.clip(w_all, lo, hi)
        w_s = w_all[: len(sc_df)]
        w_t = w_all[len(sc_df) :]

        ess = float((w_s.sum() ** 2) / max(float((w_s ** 2).sum()), 1e-12))
        ess_pct = float(100.0 * ess / len(w_s))
        p_inf_all = float(np.median(w_t / (w_s.sum() + w_t)))

        sc_df2 = sc_df.copy()
        sc_df2["_w"] = w_s
        sc_df2["_bk"] = [_canonical_stratum_key(r) for r in sc_df2.itertuples(index=False)]
        tg_bks = [_canonical_stratum_key(r) for r in tg_df.itertuples(index=False)]

        p_inf_mals: list[float] = []
        clamped = 0
        refs = np.zeros(len(tg_df), dtype=int)
        absts = np.zeros(len(tg_df), dtype=int)
        for i, r in enumerate(tg_df.itertuples(index=False)):
            bk = tg_bks[i]
            sub_s = sc_df2[sc_df2["_bk"] == bk]
            if len(sub_s) == 0:
                sub_s = sc_df2[sc_df2["modality"].astype(str).str.upper() == str(r.modality).upper()]
            mal_s = sub_s[sub_s["malignancy_binary"] == 1]
            ben_s = sub_s[sub_s["malignancy_binary"] == 0]
            wt_i = float(w_t[i])
            sm = 1.0 - mal_s["p_mal"].to_numpy(float)
            wm = mal_s["_w"].to_numpy(float)
            p_inf_m = float(wt_i / (float(wm.sum()) + wt_i)) if len(wm) > 0 else 1.0
            p_inf_mals.append(p_inf_m)
            if p_inf_m > 0.05 or len(sm) == 0:
                q1 = 1.0
                clamped += 1
            else:
                q1 = float(weighted_conformal_quantile(sm, wm, wt_i, 0.05))
            sb = ben_s["p_mal"].to_numpy(float)
            wb = ben_s["_w"].to_numpy(float)
            q0 = float(weighted_conformal_quantile(sb, wb, wt_i, 0.15)) if len(sb) > 0 else 1.0
            s_i = float(r.p_mal)
            in_m = (1.0 - s_i) <= q1
            in_b = s_i <= q0
            refs[i] = 0 if (in_b and not in_m) else 1
            absts[i] = 1 if (in_b == in_m) else 0

        yt = tg_df["malignancy_binary"].to_numpy(int)
        return {
            "provenance": "head11",
            "mode": mode,
            "dom_auroc": dom_auc,
            "ess": ess,
            "ess_pct": ess_pct,
            "median_p_inf_all": p_inf_all,
            "median_p_inf_mal": float(np.median(p_inf_mals)),
            "clamped_pct": float(100.0 * clamped / max(1, len(tg_df))),
            "sens": float(refs[yt == 1].mean()),
            "spec": float((refs[yt == 0] == 0).mean()),
            "abst": float(absts.mean()),
        }

    mal_idx_arr = np.array(list(MALIGNANT_11_INDICES), dtype=int)
    bb_h11_logits: dict[str, pd.Series] = {}
    for bk in BACKBONES:
        ck = torch.load(ROOT / "data" / "weights" / f"v2_{bk}.pt", map_location="cpu", weights_only=False)
        w11 = ck["fusion_state_dict"]["head_11class.weight"].numpy().astype(np.float64)
        b11 = ck["fusion_state_dict"]["head_11class.bias"].numpy().astype(np.float64)
        p_bk = pd.read_parquet(PROC / f"predictions_{bk}.parquet").set_index("lesion_uid")
        Z = np.stack(p_bk["z_joint"].to_numpy(), axis=0).astype(np.float64)
        L11 = Z @ w11.T + b11[None, :]
        p11 = softmax(L11, axis=1)
        pm = np.clip(p11[:, mal_idx_arr].sum(axis=1), 1e-7, 1.0 - 1e-7)
        bb_h11_logits[bk] = pd.Series(logit(pm), index=p_bk.index.astype(str))

    for df_ref in (ta_cal_h11, ta_test_h11, tb_h11):
        uids_r = df_ref["lesion_uid"].astype(str)
        for bk in BACKBONES:
            df_ref[f"logit11_mal_{bk}"] = bb_h11_logits[bk].loc[uids_r].to_numpy(float)

    pad_clin_cal = ta_cal_h11[ta_cal_h11["modality"].astype(str).str.upper() == "CLINICAL"]
    lowdim_h11 = {
        "provenance": "head11",
        "pca16_mod": {
            "TIER_A_IID_CTRL": _run_lowdim_wcp(ta_cal_h11, ta_test_h11, "pca16_mod"),
            "MRA_MIDAS": _run_lowdim_wcp(ta_cal_h11, tb_h11[tb_h11["source_dataset"] == "mra_midas"], "pca16_mod"),
            "TIER_B_POOLED": _run_lowdim_wcp(ta_cal_h11, tb_h11, "pca16_mod"),
            "DDI": _run_lowdim_wcp(ta_cal_h11, tb_h11[tb_h11["source_dataset"] == "ddi"], "pca16_mod"),
            "DDI2": _run_lowdim_wcp(ta_cal_h11, tb_h11[tb_h11["source_dataset"] == "ddi2"], "pca16_mod"),
            "FST_IV_VI": _run_lowdim_wcp(ta_cal_h11, tb_h11[tb_h11["fst_clinician"].isin([4, 5, 6])], "pca16_mod"),
        },
        "h11_3logits_mod": {
            "MRA_MIDAS": _run_lowdim_wcp(ta_cal_h11, tb_h11[tb_h11["source_dataset"] == "mra_midas"], "h11_3logits_mod"),
            "DDI": _run_lowdim_wcp(ta_cal_h11, tb_h11[tb_h11["source_dataset"] == "ddi"], "h11_3logits_mod"),
            "DDI2": _run_lowdim_wcp(ta_cal_h11, tb_h11[tb_h11["source_dataset"] == "ddi2"], "h11_3logits_mod"),
            "FST_IV_VI": _run_lowdim_wcp(ta_cal_h11, tb_h11[tb_h11["fst_clinician"].isin([4, 5, 6])], "h11_3logits_mod"),
        },
        "h11_3logits_clin": {
            "n_src_clin": int(len(pad_clin_cal)),
            "DDI": _run_lowdim_wcp(pad_clin_cal, tb_h11[tb_h11["source_dataset"] == "ddi"], "h11_3logits_clin"),
            "DDI2": _run_lowdim_wcp(pad_clin_cal, tb_h11[tb_h11["source_dataset"] == "ddi2"], "h11_3logits_clin"),
        },
    }
    return {"table2b_head11": table2b_h11, "suppl_table4a_lowdim_head11": lowdim_h11}


def _eval_recalibrated_lscp_head11(
    val_df_746: pd.DataFrame,
    src_cal: pd.DataFrame,
    tb_all: pd.DataFrame,
) -> dict[str, Any]:
    """Out-of-sample val (n=746) 1-param temperature AND 2-param Platt LS-CP on Head-11.

    NEVER fits recalibration parameters on src_cal!
    Separates pure concept shift (Global LS-CP + MRA-MIDAS Paired n_ben=241) from
    finite-sample clinical weighting collapse (val clinical 105/9, src_cal clinical 147/9).
    """
    p_s = src_cal["p_mal11_ak1"].to_numpy(float)
    y_s = src_cal["malignancy_binary"].to_numpy(int)
    pi_s = float(y_s.mean())

    val_mod_info: dict[str, dict[str, Any]] = {}
    src_cal_mod_counts: dict[str, dict[str, Any]] = {}
    for mod_u in ("PAIRED", "DERMOSCOPIC", "CLINICAL"):
        sub_v = val_df_746[val_df_746["modality"].astype(str).str.upper() == mod_u]
        sub_c = src_cal[src_cal["modality"].astype(str).str.upper() == mod_u]
        zv = logit(np.clip(sub_v["p_mal11_ak1"].to_numpy(float), 1e-6, 1.0 - 1e-6))
        yv = sub_v["malignancy_binary"].to_numpy(int)
        t_val = _fit_temp_1d(zv, yv)
        a_val, b_val = _fit_platt_2d(zv, yv)
        val_mod_info[mod_u] = {
            "n": int(len(sub_v)),
            "n_mal": int((yv == 1).sum()),
            "n_ben": int((yv == 0).sum()),
            "prev": float(yv.mean()),
            "temp_1param": t_val,
            "platt_a": a_val,
            "platt_b": b_val,
        }
        yc = sub_c["malignancy_binary"].to_numpy(int)
        src_cal_mod_counts[mod_u] = {
            "n": int(len(sub_c)),
            "n_mal": int((yc == 1).sum()),
            "n_ben": int((yc == 0).sum()),
            "prev": float(yc.mean()),
        }

    targets = {
        "TIER_B_POOLED": tb_all,
        "MRA_MIDAS": tb_all[tb_all["source_dataset"] == "mra_midas"],
        "MRA_MIDAS_PAIRED": tb_all[(tb_all["source_dataset"] == "mra_midas") & (tb_all["modality"].astype(str).str.upper() == "PAIRED")],
        "DDI": tb_all[tb_all["source_dataset"] == "ddi"],
        "DDI2": tb_all[tb_all["source_dataset"] == "ddi2"],
        "FST_IV_VI": tb_all[tb_all["fst_clinician"].isin([4, 5, 6])],
    }

    def _run_mod_strat(tg: pd.DataFrame, mode: str) -> dict[str, Any]:
        pt = tg["p_mal11_ak1"].to_numpy(float)
        yt = tg["malignancy_binary"].to_numpy(int)
        mel_t = (tg["dx_11class"].fillna("").astype(str).str.lower() == "mel").to_numpy()
        in1 = np.zeros(len(tg), dtype=bool)
        in0 = np.zeros(len(tg), dtype=bool)
        ess_by_mod: dict[str, float] = {}
        w0_w1_by_mod: dict[str, float] = {}
        pi_hat_by_mod: dict[str, float] = {}
        for mod_u, g_idx in tg.groupby(tg["modality"].astype(str).str.upper()).groups.items():
            pos = tg.index.get_indexer(g_idx)
            vm = val_mod_info[str(mod_u)]
            src_m = src_cal[src_cal["modality"].astype(str).str.upper() == str(mod_u)]
            zs_m = logit(np.clip(src_m["p_mal11_ak1"].to_numpy(float), 1e-6, 1.0 - 1e-6))
            zt_m = logit(np.clip(pt[pos], 1e-6, 1.0 - 1e-6))
            if mode == "val_temp_1param":
                ps_m = expit(zs_m / vm["temp_1param"])
                pt_m = expit(zt_m / vm["temp_1param"])
            elif mode == "val_platt_2param":
                ps_m = expit(vm["platt_a"] * zs_m + vm["platt_b"])
                pt_m = expit(vm["platt_a"] * zt_m + vm["platt_b"])
            else:
                raise ValueError(mode)
            ys_m = src_m["malignancy_binary"].to_numpy(int)
            pi_sm = float(ys_m.mean())
            pi_hm, p_post_m = _mlls_em_prior(pt_m, pi_sm)
            num_sm = np.clip(ps_m, 1e-6, 1.0 - 1e-6) * (pi_hm / pi_sm)
            den_sm = num_sm + (1.0 - np.clip(ps_m, 1e-6, 1.0 - 1e-6)) * ((1.0 - pi_hm) / (1.0 - pi_sm))
            p_ls_sm = num_sm / np.clip(den_sm, 1e-12, None)
            w1_m = pi_hm / max(pi_sm, 1e-6)
            w0_m = (1.0 - pi_hm) / max(1.0 - pi_sm, 1e-6)
            ws_m = np.where(ys_m == 1, w1_m, w0_m)
            ess_m = float((ws_m.sum() ** 2) / max(float((ws_m ** 2).sum()), 1e-12))
            ess_by_mod[str(mod_u)] = ess_m
            w0_w1_by_mod[str(mod_u)] = float(w0_m / max(w1_m, 1e-9))
            pi_hat_by_mod[str(mod_u)] = float(pi_hm)
            sc_m = np.where(ys_m == 1, 1.0 - p_ls_sm, p_ls_sm)
            q1_m = float(weighted_conformal_quantile(sc_m, ws_m, w1_m, 0.05))
            q0_m = float(weighted_conformal_quantile(sc_m, ws_m, w0_m, 0.05))
            in1[pos] = (1.0 - p_post_m) <= q1_m
            in0[pos] = p_post_m <= q0_m
        ref = ~(in0 & (~in1))
        cov = float(np.where(yt == 1, in1, in0).mean())
        return {
            "marginal_cov": cov,
            "sens": float(ref[yt == 1].mean()),
            "spec": float((~ref[yt == 0]).mean()),
            "mel_sens": float(ref[mel_t].mean()) if mel_t.sum() > 0 else float("nan"),
            "ess_by_mod": ess_by_mod,
            "w0_over_w1_by_mod": w0_w1_by_mod,
            "mlls_pi_by_mod": pi_hat_by_mod,
        }

    out: dict[str, Any] = {
        "provenance": "head11",
        "recalibration_fit_split": "val_746_overlap_free_out_of_sample",
        "val_mod_params": val_mod_info,
        "src_cal_mod_counts": src_cal_mod_counts,
        "targets": {},
    }
    for tk, tg in targets.items():
        pt = tg["p_mal11_ak1"].to_numpy(float)
        yt = tg["malignancy_binary"].to_numpy(int)
        mel_t = (tg["dx_11class"].fillna("").astype(str).str.lower() == "mel").to_numpy()
        pi_hat_g, p_post_g = _mlls_em_prior(pt, pi_s)
        num_sg = np.clip(p_s, 1e-6, 1.0 - 1e-6) * (pi_hat_g / pi_s)
        den_sg = num_sg + (1.0 - np.clip(p_s, 1e-6, 1.0 - 1e-6)) * ((1.0 - pi_hat_g) / (1.0 - pi_s))
        p_ls_src_g = num_sg / np.clip(den_sg, 1e-12, None)
        w1_g = pi_hat_g / max(pi_s, 1e-6)
        w0_g = (1.0 - pi_hat_g) / max(1.0 - pi_s, 1e-6)
        w_s_g = np.where(y_s == 1, w1_g, w0_g)
        ess_g = float((w_s_g.sum() ** 2) / max(float((w_s_g ** 2).sum()), 1e-12))
        s_cal_g = np.where(y_s == 1, 1.0 - p_ls_src_g, p_ls_src_g)
        q1_g = float(weighted_conformal_quantile(s_cal_g, w_s_g, w1_g, 0.05))
        q0_g = float(weighted_conformal_quantile(s_cal_g, w_s_g, w0_g, 0.05))
        in1_g = (1.0 - p_post_g) <= q1_g
        in0_g = p_post_g <= q0_g
        ref_g = ~(in0_g & (~in1_g))
        cov_g = float(np.where(yt == 1, in1_g, in0_g).mean())

        brier_raw = float(np.mean((pt - yt) ** 2))
        brier_em = float(np.mean((p_post_g - yt) ** 2))
        out["targets"][tk] = {
            "n": int(len(tg)),
            "n_mal": int((yt == 1).sum()),
            "n_ben": int((yt == 0).sum()),
            "true_pi": float(yt.mean()),
            "mlls_pi_global": float(pi_hat_g),
            "brier_raw": brier_raw,
            "brier_mlls": brier_em,
            "brier_pct_change": float(100.0 * (brier_em - brier_raw) / max(brier_raw, 1e-12)),
            "global": {
                "marginal_cov": cov_g,
                "sens": float(ref_g[yt == 1].mean()),
                "spec": float((~ref_g[yt == 0]).mean()),
                "mel_sens": float(ref_g[mel_t].mean()) if mel_t.sum() > 0 else float("nan"),
                "ess": ess_g,
                "w0_over_w1": float(w0_g / max(w1_g, 1e-9)),
            },
            "modality_val_temp_1param": _run_mod_strat(tg, "val_temp_1param"),
            "modality_val_platt_2param": _run_mod_strat(tg, "val_platt_2param"),
        }
    return out


def _eval_head11_aci_8variant_ablation(src_cal: pd.DataFrame, tb_all: pd.DataFrame) -> dict[str, Any]:
    """8-variant 10%-audit ACI component ablation strictly on Head-11 (Suppl. Table 4c)."""
    targets = {
        "TIER_B_POOLED": tb_all,
        "DDI": tb_all[tb_all["source_dataset"] == "ddi"],
        "DDI2": tb_all[tb_all["source_dataset"] == "ddi2"],
        "FST_IV_VI": tb_all[tb_all["fst_clinician"].isin([4, 5, 6])],
    }

    def _pack(r: dict[str, Any]) -> dict[str, float]:
        return {
            "sens_mean": float(r["sensitivity_mean"]),
            "sens_sd": float(r["sensitivity_sd"]),
            "eff_spec_mean": float(r["effective_specificity_mean"]),
            "alpha_freeze_frac": float(r.get("alpha_freeze_frac_mean", 0.0)),
            "q1_freeze_frac": float(r.get("q1_freeze_frac_mean", 0.0)),
            "bank_active_frac": float(r.get("target_bank_active_frac_mean", 0.0)),
        }

    out: dict[str, Any] = {"provenance": "head11", "audit_rate": 0.10, "variants": {}}
    specs = [
        ("1_ipw_base_a005", "ipw", {"alpha0": 0.05}),
        ("2_aipw_a005", "dr", {"alpha0": 0.05, "variance_scale_step": False, "use_online_target_bank": False, "stratify_bank": True, "stratify_alpha": True}),
        ("3_aipw_sqrtpi_a005", "dr", {"alpha0": 0.05, "variance_scale_step": True, "use_online_target_bank": False, "stratify_bank": True, "stratify_alpha": True}),
        ("4_aipw_sqrtpi_unstrbank_a005", "dr", {"alpha0": 0.05, "variance_scale_step": True, "use_online_target_bank": True, "stratify_bank": False, "stratify_alpha": True}),
        ("5_aipw_sqrtpi_stratbank_a005", "dr", {"alpha0": 0.05, "variance_scale_step": True, "use_online_target_bank": True, "stratify_bank": True, "stratify_alpha": True}),
        ("6_ipw_base_a001", "ipw", {"alpha0": 0.01}),
        ("7_aipw_sqrtpi_a001", "dr", {"alpha0": 0.01, "variance_scale_step": True, "use_online_target_bank": False, "stratify_bank": True, "stratify_alpha": True}),
        ("8_full_dr_stratbank_a001", "dr", {"alpha0": 0.01, "variance_scale_step": True, "use_online_target_bank": True, "stratify_bank": True, "stratify_alpha": True}),
    ]
    for vname, kind, kw in specs:
        out["variants"][vname] = {}
        for tk, tg in targets.items():
            if kind == "ipw":
                res = run_online_aci_simulation(
                    src_cal, tg, feedback_mode="ipw_audit", audit_rate=0.10,
                    gamma=0.01, delay=10, n_perms=20, seed=42, alpha0=kw["alpha0"],
                )
            else:
                res = run_dr_aci_simulation(
                    src_cal, tg, audit_rate=0.10, gamma=0.01, delay=10, n_perms=20, seed=42,
                    require_non_degenerate_bank=True, **kw,
                )
            out["variants"][vname][tk] = _pack(res)
    return out


def _eval_modality_ontology_fst_decomp(h11: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    """Main-Text Analysis 1: 2x2 Modality x Pathology Ontology FST IV-VI Decomposition."""
    tb = test_df[test_df["source_dataset"].isin(TIER_B_DS)].copy()
    tr = h11[(h11["split"] == "train") & (h11["source_dataset"].isin(TIER_A_DS))].copy()

    def _auc_block(sub: pd.DataFrame, score_col: str = "p_mal11_ak1") -> dict[str, Any]:
        y = sub["malignancy_binary"].to_numpy(int)
        s = sub[score_col].to_numpy(float)
        p = sub["patient_uid"].astype(str).to_numpy()
        out_b: dict[str, Any] = {"n": int(len(sub)), "n_mal": int((y == 1).sum()), "n_ben": int((y == 0).sum())}
        if len(np.unique(y)) == 2:
            out_b["auroc"] = float(roc_auc_score(y, s))
            out_b["ci"] = list(_cluster_boot_ci(y, s, p, n_boot=2000, seed=42))
        else:
            out_b["auroc"] = float("nan")
            out_b["ci"] = [float("nan"), float("nan")]
        return out_b

    tb_f13 = tb[tb["fst_clinician"].isin([1, 2, 3])]
    tb_f46 = tb[tb["fst_clinician"].isin([4, 5, 6])]
    tb_f13_clin = tb_f13[tb_f13["modality"].astype(str).str.upper() == "CLINICAL"]
    tb_f46_clin = tb_f46[tb_f46["modality"].astype(str).str.upper() == "CLINICAL"]
    tb_f13_pair = tb_f13[tb_f13["modality"].astype(str).str.upper() == "PAIRED"]
    tb_f46_pair = tb_f46[tb_f46["modality"].astype(str).str.upper() == "PAIRED"]

    # Core-class (excl. mal_oth) vs full clinical-only comparison
    core_mal = {"mel", "bcc", "sccka", "akiec"}
    f13_clin_core = tb_f13_clin[(tb_f13_clin["malignancy_binary"] == 0) | (tb_f13_clin["dx_11class"].isin(core_mal))]
    f46_clin_core = tb_f46_clin[(tb_f46_clin["malignancy_binary"] == 0) | (tb_f46_clin["dx_11class"].isin(core_mal))]

    # Pathology breakdown in external FST IV-VI malignancies & all FST IV-VI malignancies
    f46_all_test = test_df[test_df["fst_clinician"].isin([4, 5, 6])]
    ext_f46_mal = tb_f46[tb_f46["malignancy_binary"] == 1]
    all_f46_mal = f46_all_test[f46_all_test["malignancy_binary"] == 1]

    raw_gap = float(roc_auc_score(tb_f13["malignancy_binary"], tb_f13["p_mal11_ak1"]) - roc_auc_score(tb_f46["malignancy_binary"], tb_f46["p_mal11_ak1"]))
    clin_gap = float(roc_auc_score(tb_f13_clin["malignancy_binary"], tb_f13_clin["p_mal11_ak1"]) - roc_auc_score(tb_f46_clin["malignancy_binary"], tb_f46_clin["p_mal11_ak1"]))
    pct_gap_explained_by_modality = float(100.0 * (1.0 - clin_gap / max(raw_gap, 1e-9)))

    return {
        "external_tier_b_overall": {
            "fst_i_iii": _auc_block(tb_f13),
            "fst_iv_vi": _auc_block(tb_f46),
            "raw_gap": raw_gap,
        },
        "external_tier_b_clinical_only": {
            "fst_i_iii": _auc_block(tb_f13_clin),
            "fst_iv_vi": _auc_block(tb_f46_clin),
            "clinical_matched_gap": clin_gap,
            "pct_raw_gap_explained_by_modality": pct_gap_explained_by_modality,
        },
        "external_tier_b_paired": {
            "fst_i_iii": _auc_block(tb_f13_pair),
            "fst_iv_vi": _auc_block(tb_f46_pair),
        },
        "external_tier_b_clinical_core_cancers_only": {
            "fst_i_iii": _auc_block(f13_clin_core),
            "fst_iv_vi": _auc_block(f46_clin_core),
        },
        "ontology_counts": {
            "ext_fst46_mal_total": int(len(ext_f46_mal)),
            "ext_fst46_mal_by_dx": {str(k): int(v) for k, v in ext_f46_mal["dx_11class"].value_counts().items()},
            "ext_fst46_mal_oth_pct": float(100.0 * (ext_f46_mal["dx_11class"] == "mal_oth").mean()),
            "all_test_fst46_mal_total": int(len(all_f46_mal)),
            "all_test_fst46_mal_oth_count": int((all_f46_mal["dx_11class"] == "mal_oth").sum()),
            "all_test_fst46_mal_oth_pct": float(100.0 * (all_f46_mal["dx_11class"] == "mal_oth").mean()),
            "tier_a_train_total": int(len(tr)),
            "tier_a_train_mal_oth_count": int((tr["dx_11class"] == "mal_oth").sum()),
            "tier_a_train_mal_oth_pct": float(100.0 * (tr["dx_11class"] == "mal_oth").mean()),
            "tier_a_train_fst46_count": int(tr["fst_clinician"].isin([4, 5, 6]).sum()),
            "tier_a_train_fst46_pct": float(100.0 * tr["fst_clinician"].isin([4, 5, 6]).mean()),
            "test_fst6_count": int((test_df["fst_clinician"] == 6).sum()),
            "test_acral_total": int((test_df["anatomical_domain"] == "ACRAL_GLABROUS").sum()),
            "test_acral_bald_count": int(((test_df["anatomical_domain"] == "ACRAL_GLABROUS") & (test_df["source_dataset"] == "bald")).sum()),
            "test_acral_external_count": int(((test_df["anatomical_domain"] == "ACRAL_GLABROUS") & (test_df["source_dataset"].isin(TIER_B_DS))).sum()),
        },
    }


def _eval_vlm_mel_vs_kc(
    pool_h11: pd.DataFrame,
    c_df: pd.DataFrame,
    zs_df: pd.DataFrame,
    lora_fm: pd.DataFrame,
) -> dict[str, Any]:
    """Main-Text Analysis 2: VLM Mel-vs-Benign & KC-vs-Benign Breakdown on VLM-500 (Overall & External Tier-B)."""
    pool_uids = pool_h11["lesion_uid"].astype(str).to_numpy()
    dx = pool_h11["dx_11class"].fillna("").astype(str).str.lower().to_numpy()
    y = pool_h11["malignancy_binary"].to_numpy(int)
    pids = pool_h11["patient_uid"].astype(str).to_numpy()
    is_tb = pool_h11["source_dataset"].isin(TIER_B_DS).to_numpy()

    is_ben = (y == 0)
    is_mel = (dx == "mel")
    is_kc = np.isin(dx, ["bcc", "sccka", "akiec"])

    models: dict[str, np.ndarray] = {
        "head11_p_mal": pool_h11["p_mal11_ak1"].to_numpy(float),
        "head11_l_mel": pool_h11["l_mel_eq"].to_numpy(float),
        "lora_mg4_448_fixedmod": lora_fm.loc[pool_uids, "p_mal"].to_numpy(float),
        "zs_dermlip_panderm": zs_df[zs_df["model_tag"] == "dermlip_panderm_zeroshot"].set_index("lesion_uid").loc[pool_uids, "p_zeroshot_mal"].to_numpy(float),
        "zs_dermfm_zero": zs_df[zs_df["model_tag"] == "dermfm_zero_zeroshot"].set_index("lesion_uid").loc[pool_uids, "p_zeroshot_mal"].to_numpy(float),
    }
    for mtag in ("medgemma_4b_it", "medgemma_27b_it", "qwen2_5_vl_3b_instruct", "qwen2_5_vl_7b", "qwen2_5_vl_32b", "llama_3_2_11b_vision"):
        models[f"zs_{mtag}_P1"] = c_df[c_df["model_tag"] == mtag].set_index("lesion_uid").loc[pool_uids, "p_P1_mal_aligned"].to_numpy(float)

    def _sub_eval(sc: np.ndarray, pos_mask: np.ndarray, scope_mask: np.ndarray) -> dict[str, Any]:
        m = scope_mask & (pos_mask | is_ben)
        ym = pos_mask[m].astype(int)
        sm = sc[m]
        pm = pids[m]
        auc = float(roc_auc_score(ym, sm))
        lo, hi = _cluster_boot_ci(ym, sm, pm, n_boot=2000, seed=42)
        return {"n_pos": int(ym.sum()), "n_ben": int((ym == 0).sum()), "auroc": auc, "ci": [lo, hi]}

    out: dict[str, Any] = {
        "counts": {
            "overall_mel": int(is_mel.sum()),
            "overall_kc": int(is_kc.sum()),
            "overall_ben": int(is_ben.sum()),
            "tier_b_mel": int((is_tb & is_mel).sum()),
            "tier_b_kc": int((is_tb & is_kc).sum()),
            "tier_b_ben": int((is_tb & is_ben).sum()),
        },
        "models": {},
    }
    all_m = np.ones(len(pool_h11), dtype=bool)
    for mname, sc in models.items():
        out["models"][mname] = {
            "overall_mel_vs_ben": _sub_eval(sc, is_mel, all_m),
            "overall_kc_vs_ben": _sub_eval(sc, is_kc, all_m),
            "tier_b_mel_vs_ben": _sub_eval(sc, is_mel, is_tb),
            "tier_b_kc_vs_ben": _sub_eval(sc, is_kc, is_tb),
        }
    return out


def _eval_suppl_geometry_and_nonlinear_probes(h11: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    """Suppl. Table 6a: cos(w_c, w_mal) on frozen v2_*.pt + nonlinear MLP/RBF-SVM on frozen co-trained v2 z_joint."""
    # 1. Exact cosine geometry on frozen v2_*.pt
    cos_by_bk: dict[str, dict[str, float]] = {}
    for bk in BACKBONES:
        ck = torch.load(ROOT / "data" / "weights" / f"v2_{bk}.pt", map_location="cpu", weights_only=False)
        sd = ck["fusion_state_dict"]
        w11 = sd["head_11class.weight"].float().numpy()
        wm = sd["head_mal.weight"].float().numpy()
        w_bin = wm[1] - wm[0]
        w_bin_n = w_bin / max(float(np.linalg.norm(w_bin)), 1e-12)
        cos_by_bk[bk] = {}
        for idx_c, cls_enum in enumerate(DX11_ORDER):
            wc = w11[idx_c]
            wc_n = wc / max(float(np.linalg.norm(wc)), 1e-12)
            cos_by_bk[bk][cls_enum.value] = float(np.dot(wc_n, w_bin_n))

    # 2. Nonlinear MLP & RBF-SVM binary probes on frozen CO-TRAINED v2 z_joint (NOT Arm 0!)
    in_scope = (h11["biopsy_proven"] == True) & (h11["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    tr_df = h11[(h11["split"] == "train") & (h11["source_dataset"].isin(TIER_A_DS))].copy()
    tr_uids = tr_df["lesion_uid"].astype(str).to_numpy()
    te_uids = test_df["lesion_uid"].astype(str).to_numpy()
    y_tr = tr_df["malignancy_binary"].to_numpy(int)
    y_te = test_df["malignancy_binary"].to_numpy(int)
    dx_te = test_df["dx_11class"].fillna("").astype(str).str.lower().to_numpy()
    pids_te = test_df["patient_uid"].astype(str).to_numpy()

    mlp_logits, svm_logits = [], []
    for bk in BACKBONES:
        pbk = pd.read_parquet(PROC / f"predictions_{bk}.parquet").set_index("lesion_uid")
        X_tr = np.vstack(pbk.loc[tr_uids, "z_joint"].to_numpy()).astype(np.float32)
        X_te = np.vstack(pbk.loc[te_uids, "z_joint"].to_numpy()).astype(np.float32)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)

        mlp = MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, early_stopping=True, random_state=42)
        mlp.fit(X_tr_s, y_tr)
        p_mlp = np.clip(mlp.predict_proba(X_te_s)[:, 1], 1e-6, 1.0 - 1e-6)
        mlp_logits.append(logit(p_mlp))

        svm = SVC(kernel="rbf", C=1.0, probability=False, random_state=42)
        svm.fit(X_tr_s, y_tr)
        svm_logits.append(svm.decision_function(X_te_s).astype(np.float64))

    s_mlp_eq = expit(np.mean(mlp_logits, axis=0))
    s_svm_eq = np.mean(svm_logits, axis=0)

    mvb_base = (dx_te == "mel") | (y_te == 0)
    strata = {
        "OVERALL": np.ones(len(test_df), dtype=bool),
        "TIER_A_INTERNAL": test_df["source_dataset"].isin(TIER_A_DS).to_numpy(),
        "TIER_B_EXTERNAL": test_df["source_dataset"].isin(TIER_B_DS).to_numpy(),
        "CLINICAL_ONLY": (test_df["modality"].astype(str).str.upper() == "CLINICAL").to_numpy(),
        "FST_I_III": test_df["fst_clinician"].isin([1, 2, 3]).to_numpy(),
        "FST_IV_VI": test_df["fst_clinician"].isin([4, 5, 6]).to_numpy(),
        "ACRAL_GLABROUS": (test_df["anatomical_domain"].astype(str) == "ACRAL_GLABROUS").to_numpy(),
    }
    nl_out: dict[str, Any] = {
        "embedding_source": "cotrained_v2_frozen_z_joint",
        "overall_malignancy_auroc": {
            "mlp_binary": float(roc_auc_score(y_te, s_mlp_eq)),
            "rbf_svm_binary": float(roc_auc_score(y_te, s_svm_eq)),
        },
        "tier_b_malignancy_auroc": {
            "mlp_binary": float(roc_auc_score(y_te[strata["TIER_B_EXTERNAL"]], s_mlp_eq[strata["TIER_B_EXTERNAL"]])),
            "rbf_svm_binary": float(roc_auc_score(y_te[strata["TIER_B_EXTERNAL"]], s_svm_eq[strata["TIER_B_EXTERNAL"]])),
        },
        "melanoma_vs_benign": {},
    }
    for sk, sm in strata.items():
        m = sm & mvb_base
        ym = (dx_te[m] == "mel").astype(int)
        pm = pids_te[m]
        nl_out["melanoma_vs_benign"][sk] = {
            "mlp_binary_auroc": float(roc_auc_score(ym, s_mlp_eq[m])),
            "mlp_binary_ci": list(_cluster_boot_ci(ym, s_mlp_eq[m], pm, n_boot=2000, seed=42)),
            "rbf_svm_binary_auroc": float(roc_auc_score(ym, s_svm_eq[m])),
            "rbf_svm_binary_ci": list(_cluster_boot_ci(ym, s_svm_eq[m], pm, n_boot=2000, seed=42)),
        }

    return {"cosine_w_c_vs_w_mal_v2": cos_by_bk, "nonlinear_binary_probes_cotrained_v2": nl_out}


def main() -> int:
    print("1/7 Loading clean master index, Head-11 predictions, and Final Freeze parquets...", flush=True)
    h11 = pd.read_parquet(PROC / "predictions_head11_all.parquet")
    mi = pd.read_parquet(PROC / "master_index_clean_eval.parquet")

    ov_uids = set(VAL_OVERLAP_UIDS)
    ov_json = PROC / "dermfm_pretraining_overlaps.json"
    if ov_json.exists():
        ov_uids |= set(json.loads(ov_json.read_text(encoding="utf-8")).get("flagged_eval_lesion_uids", []))

    in_scope = (h11["biopsy_proven"] == True) & (h11["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    val_mask_746 = (h11["split"] == "val") & in_scope & (~h11["lesion_uid"].astype(str).isin(ov_uids))
    assert int(val_mask_746.sum()) == 746, f"Expected 746 overlap-free val rows, got {int(val_mask_746.sum())}"

    val_df_746 = h11[val_mask_746].copy()
    cal_df = h11[(h11["split"] == "cal") & in_scope].copy()
    test_df = h11[(h11["split"] == "test") & in_scope].copy()
    cal_df["stratum_key"] = [_canonical_stratum_key(r) for r in cal_df.itertuples(index=False)]
    test_df["stratum_key"] = [_canonical_stratum_key(r) for r in test_df.itertuples(index=False)]
    assert len(test_df) == 2238, f"Expected 2238 test rows, got {len(test_df)}"

    # ==========================================================================
    # 2/7 FIVE-ARM CAUSAL ABLATION (+ UNWEIGHTED HEAD-11 P_11(mal) DILUTION)
    # ==========================================================================
    print("2/7 Computing 5-arm causal ablation (incl. unweighted Head-11 P_11(mal))...", flush=True)
    v2_probe = pd.read_parquet(FF_DIR / "cotrained_v2_mc5_probe.parquet").set_index("lesion_uid")
    arm_pqs = {
        "arm0_pure_binary": pd.read_parquet(FF_DIR / "arm0_pure_binary_predictions.parquet").set_index("lesion_uid"),
        "arm1_binary_concepts": pd.read_parquet(FF_DIR / "arm1_binary_concepts_predictions.parquet").set_index("lesion_uid"),
        "arm2_mel_weighted_binary": pd.read_parquet(FF_DIR / "arm2_mel_weighted_binary_predictions.parquet").set_index("lesion_uid"),
        "arm3_biopsy_only_head11": pd.read_parquet(FF_DIR / "arm3_biopsy_only_head11_predictions.parquet").set_index("lesion_uid"),
    }

    val_uids_746 = h11.loc[val_mask_746, "lesion_uid"].astype(str).to_numpy()
    val_y_746 = h11.loc[val_mask_746, "malignancy_binary"].to_numpy(float)
    test_uids = test_df["lesion_uid"].astype(str).to_numpy()
    test_y = test_df["malignancy_binary"].to_numpy(int)
    test_pids = test_df["patient_uid"].astype(str).to_numpy()
    test_dx = test_df["dx_11class"].fillna("").astype(str).str.lower().to_numpy()

    v2_test_logits = []
    v2_t_by_bk = {}
    for bk in BACKBONES:
        pbk = pd.read_parquet(PROC / f"predictions_{bk}.parquet").set_index("lesion_uid")
        lv = logit(np.clip(pbk.loc[val_uids_746, "p_mal"].to_numpy(float), 1e-6, 1 - 1e-6))
        lt = logit(np.clip(pbk.loc[test_uids, "p_mal"].to_numpy(float), 1e-6, 1 - 1e-6))
        tbk = _fit_temp_1d(lv, val_y_746)
        v2_t_by_bk[bk] = tbk
        v2_test_logits.append(lt / tbk)
    v2_bin_test = expit(np.mean(v2_test_logits, axis=0))
    v2_h11_pmal_test = test_df["p_mal11_ak1"].to_numpy(float)
    v2_h11_lmel_test = test_df["l_mel_eq"].to_numpy(float)
    v2_mc5_lmel_test = v2_probe.loc[test_uids, "l_mel_mcprobe_eq"].to_numpy(float)
    v2_eval_lmel_test = v2_probe.loc[test_uids, "l_mel_evalprobe_eq"].to_numpy(float)

    arm_scores: dict[str, dict[str, Any]] = {
        "cotrained_v2": {
            "t_by_bk_746": v2_t_by_bk,
            "p_bin": v2_bin_test,
            "p_mal11": v2_h11_pmal_test,
            "l_mel_head": v2_h11_lmel_test,
            "l_mel_mc5": v2_mc5_lmel_test,
            "l_mel_eval": v2_eval_lmel_test,
        }
    }
    for aname, adf in arm_pqs.items():
        t_bks = {}
        scaled_test_l = []
        for bk in BACKBONES:
            lv = adf.loc[val_uids_746, f"bin_logit_{bk}"].to_numpy(float)
            lt = adf.loc[test_uids, f"bin_logit_{bk}"].to_numpy(float)
            tbk = _fit_temp_1d(lv, val_y_746)
            t_bks[bk] = tbk
            scaled_test_l.append(lt / tbk)
        d_arm: dict[str, Any] = {
            "t_by_bk_746": t_bks,
            "p_bin": expit(np.mean(scaled_test_l, axis=0)),
            "p_mal11": adf.loc[test_uids, "h11_p_mal_eq"].to_numpy(float) if "h11_p_mal_eq" in adf.columns else adf.loc[test_uids, "p_mal11_mcprobe_eq"].to_numpy(float),
            "l_mel_mc5": adf.loc[test_uids, "l_mel_mcprobe_eq"].to_numpy(float),
            "l_mel_eval": adf.loc[test_uids, "l_mel_evalprobe_eq"].to_numpy(float),
        }
        if "h11_l_mel_eq" in adf.columns:
            d_arm["l_mel_head"] = adf.loc[test_uids, "h11_l_mel_eq"].to_numpy(float)
        arm_scores[aname] = d_arm

    strata_masks = {
        "OVERALL": np.ones(len(test_df), dtype=bool),
        "TIER_A_INTERNAL": test_df["source_dataset"].isin(TIER_A_DS).to_numpy(),
        "TIER_B_EXTERNAL": test_df["source_dataset"].isin(TIER_B_DS).to_numpy(),
        "CLINICAL_ONLY": (test_df["modality"].astype(str).str.upper() == "CLINICAL").to_numpy(),
        "FST_I_III": test_df["fst_clinician"].isin([1, 2, 3]).to_numpy(),
        "FST_IV_VI": test_df["fst_clinician"].isin([4, 5, 6]).to_numpy(),
        "ACRAL_GLABROUS": (test_df["anatomical_domain"].astype(str) == "ACRAL_GLABROUS").to_numpy(),
    }
    mvb_base = (test_dx == "mel") | (test_y == 0)

    causal_ablation: dict[str, Any] = {
        "primary_p_test": "patient_cluster_bootstrap_holm",
        "val_temp_split_n": 746,
        "arms": {},
    }
    for aname, sc_d in arm_scores.items():
        mal_summary = {}
        for sk in ("OVERALL", "TIER_A_INTERNAL", "TIER_B_EXTERNAL", "FST_IV_VI", "ACRAL_GLABROUS"):
            m = strata_masks[sk]
            mal_summary[sk] = {
                "bin_auroc": float(roc_auc_score(test_y[m], sc_d["p_bin"][m])),
                "p11_auroc": float(roc_auc_score(test_y[m], sc_d["p_mal11"][m])),
            }
        mvb_arm: dict[str, Any] = {}
        raw_p_probe_vs_bin: dict[str, float] = {}
        raw_p_cotr_vs_arm: dict[str, float] = {}
        raw_p_lmel_vs_p11: dict[str, float] = {}
        for sk, sm in strata_masks.items():
            m = sm & mvb_base
            ym = (test_dx[m] == "mel").astype(int)
            pm = test_pids[m]
            sb = sc_d["p_bin"][m]
            sp11 = sc_d["p_mal11"][m]
            smc = sc_d["l_mel_mc5"][m]
            sev = sc_d["l_mel_eval"][m]
            sh_ref = arm_scores["cotrained_v2"]["l_mel_head"][m]
            t_pr_vs_bin = _paired_cluster_boot(ym, smc, sb, pm, n_boot=2000, seed=42)
            t_cotr_vs_mc = _paired_cluster_boot(ym, sh_ref, smc, pm, n_boot=2000, seed=42)
            raw_p_probe_vs_bin[sk] = t_pr_vs_bin["boot_p"]
            raw_p_cotr_vs_arm[sk] = t_cotr_vs_mc["boot_p"]
            row_d: dict[str, Any] = {
                "n_mel": int(ym.sum()),
                "n_ben": int((ym == 0).sum()),
                "bin_auroc": float(roc_auc_score(ym, sb)),
                "bin_ci": list(_cluster_boot_ci(ym, sb, pm, n_boot=2000, seed=42)),
                "p_mal11_auroc": float(roc_auc_score(ym, sp11)),
                "p_mal11_ci": list(_cluster_boot_ci(ym, sp11, pm, n_boot=2000, seed=42)),
                "eval_probe_auroc": float(roc_auc_score(ym, sev)),
                "mc5_probe_auroc": float(roc_auc_score(ym, smc)),
                "mc5_probe_ci": list(_cluster_boot_ci(ym, smc, pm, n_boot=2000, seed=42)),
                "delta_mc5_vs_bin": t_pr_vs_bin["delta"],
                "boot_p_mc5_vs_bin": t_pr_vs_bin["boot_p"],
                "delta_cotr_h11_vs_mc5": t_cotr_vs_mc["delta"],
                "boot_p_cotr_h11_vs_mc5": t_cotr_vs_mc["boot_p"],
            }
            if "l_mel_head" in sc_d:
                sh = sc_d["l_mel_head"][m]
                t_hd_vs_bin = _paired_cluster_boot(ym, sh, sb, pm, n_boot=2000, seed=42)
                t_hd_vs_p11 = _paired_cluster_boot(ym, sh, sp11, pm, n_boot=2000, seed=42)
                row_d["head11_lmel_auroc"] = float(roc_auc_score(ym, sh))
                row_d["head11_lmel_ci"] = list(_cluster_boot_ci(ym, sh, pm, n_boot=2000, seed=42))
                row_d["delta_head11_vs_bin"] = t_hd_vs_bin["delta"]
                row_d["boot_p_head11_vs_bin"] = t_hd_vs_bin["boot_p"]
                row_d["delta_head11_vs_p11"] = t_hd_vs_p11["delta"]
                row_d["boot_p_head11_vs_p11"] = t_hd_vs_p11["boot_p"]
                raw_p_lmel_vs_p11[sk] = t_hd_vs_p11["boot_p"]
            mvb_arm[sk] = row_d
        hp_pr = _holm_adjust(raw_p_probe_vs_bin)
        hp_co = _holm_adjust(raw_p_cotr_vs_arm)
        for sk in strata_masks:
            mvb_arm[sk]["boot_holm_p_mc5_vs_bin"] = float(hp_pr[sk])
            mvb_arm[sk]["boot_holm_p_cotr_h11_vs_mc5"] = float(hp_co[sk])
        if "l_mel_head" in sc_d:
            hp_hd = _holm_adjust({sk: mvb_arm[sk]["boot_p_head11_vs_bin"] for sk in strata_masks})
            hp_hd_p11 = _holm_adjust(raw_p_lmel_vs_p11)
            for sk in strata_masks:
                mvb_arm[sk]["boot_holm_p_head11_vs_bin"] = float(hp_hd[sk])
                mvb_arm[sk]["boot_holm_p_head11_vs_p11"] = float(hp_hd_p11[sk])
        causal_ablation["arms"][aname] = {
            "t_by_bk_746": sc_d["t_by_bk_746"],
            "malignancy_auroc": mal_summary,
            "melanoma_vs_benign": mvb_arm,
        }

    # ==========================================================================
    # 3/7 UNIFIED TABLE 2c (CRC + DCA, fst_derm=False), HEAD-11 SUPPL. TABLE 1a/2a, EXACT DUNN 100-DRAW
    # ==========================================================================
    print("3/7 Computing unified CRC/DCA (fst_derm=False), Head-11 site-cal (AK=1 & AK=0), & exact Dunn 100-draw...", flush=True)
    unified_crc_dca = _eval_unified_crc_and_dca(cal_df, test_df)
    h11_site_cal_ak1 = _eval_per_archive_site_cal(cal_df, test_df, "p_mal11_ak1", y_col="y_native")
    h11_site_cal_ak0 = _eval_per_archive_site_cal(cal_df, test_df, "p_mal11_ak0", y_col="y_ak0")
    dunn_exact_bin = _eval_exact_dunn_100draw(cal_df, test_df, "p_mal", w_mel=1.0)
    dunn_exact_crc = _eval_exact_dunn_100draw(cal_df, test_df, "r_rho10_ak1", w_mel=10.0)

    # ==========================================================================
    # 4/7 100% HEAD-11 PILLAR 2 SHIFT AUDIT (PER-STRATUM alpha_{t,g}, VAL-RECAL LS-CP, 8-VARIANT ACI)
    # ==========================================================================
    print("4/7 Computing 100% Head-11 Pillar 2 shift audit (true per-stratum alpha_{t,g}, val LS-CP, 8-var ACI)...", flush=True)
    src_cal = h11[(h11["split"] == "cal") & (h11["source_dataset"].isin(TIER_A_DS)) & in_scope].copy()
    tb_all = h11[(h11["split"].isin(["cal", "test"])) & (h11["source_dataset"].isin(TIER_B_DS)) & in_scope].copy()
    dfm_z = pd.read_parquet(PROC / "predictions_dermfm_zero.parquet").set_index("lesion_uid")["z_joint"]
    src_cal["p_mal"] = src_cal["p_mal11_ak1"].to_numpy(float)
    src_cal["z_joint"] = list(dfm_z.loc[src_cal["lesion_uid"].astype(str)].to_numpy())
    tb_all["p_mal"] = tb_all["p_mal11_ak1"].to_numpy(float)
    tb_all["z_joint"] = list(dfm_z.loc[tb_all["lesion_uid"].astype(str)].to_numpy())

    wcp_h11_all = _eval_head11_lowdim_wcp(h11, src_cal, tb_all)
    lscp_h11_recal = _eval_recalibrated_lscp_head11(val_df_746, src_cal, tb_all)
    nexcp_h11 = _eval_nexcp_harmonized(src_cal, tb_all, "p_mal11_ak1")
    lowshot_h11 = _eval_lowshot_harmonized(tb_all, "p_mal11_ak1")

    stream_targets = {
        "TIER_B_POOLED": tb_all,
        "MRA_MIDAS": tb_all[tb_all["source_dataset"] == "mra_midas"],
        "DDI": tb_all[tb_all["source_dataset"] == "ddi"],
        "DDI2": tb_all[tb_all["source_dataset"] == "ddi2"],
        "FST_IV_VI": tb_all[tb_all["fst_clinician"].isin([4, 5, 6])],
    }
    aci_h11: dict[str, Any] = {"provenance": "head11", "stratify_bank": True, "stratify_alpha": True, "targets": {}}
    for tk, tg in stream_targets.items():
        zs_eval = evaluate_wcp_on_target(src_cal, tg, c_reg=0.5, alpha_fn=0.05, alpha_fp=0.15)
        aci_h11["targets"][tk] = {
            "zero_shot": zs_eval["unweighted_zero_shot"],
            "naive_0pct": run_online_aci_simulation(src_cal, tg, feedback_mode="naive_selective", audit_rate=0.0, gamma=0.01, delay=10, n_perms=20, seed=42),
            "ipw_10pct": run_online_aci_simulation(src_cal, tg, feedback_mode="ipw_audit", audit_rate=0.10, gamma=0.01, delay=10, n_perms=20, seed=42),
            "guarded_dr_stratified_10pct": run_dr_aci_simulation(
                src_cal, tg, audit_rate=0.10, alpha0=0.01, gamma=0.01, delay=10, n_perms=20, seed=42,
                variance_scale_step=True, use_online_target_bank=True, require_non_degenerate_bank=True,
                stratify_bank=True, stratify_alpha=True,
            ),
            "oracle_ub": run_online_aci_simulation(src_cal, tg, feedback_mode="oracle", audit_rate=0.0, gamma=0.01, delay=10, n_perms=20, seed=42),
        }

    # Modality-pooled clinical initialization control on FST IV-VI (n_mal=147 instead of static n_mal=10 cliff!)
    src_cal_pooled_clin = src_cal.copy()
    is_clin_src = src_cal_pooled_clin["modality"].astype(str).str.upper() == "CLINICAL"
    src_cal_pooled_clin.loc[is_clin_src, "fst_clinician"] = np.nan
    tg_f46_pooled_clin = stream_targets["FST_IV_VI"].copy()
    is_clin_tgt = tg_f46_pooled_clin["modality"].astype(str).str.upper() == "CLINICAL"
    tg_f46_pooled_clin.loc[is_clin_tgt, "fst_clinician"] = np.nan
    fst46_mod_pooled_ctrl = run_dr_aci_simulation(
        src_cal_pooled_clin, tg_f46_pooled_clin, audit_rate=0.10, alpha0=0.01, gamma=0.01, delay=10, n_perms=20, seed=42,
        variance_scale_step=True, use_online_target_bank=True, require_non_degenerate_bank=True,
        stratify_bank=True, stratify_alpha=True,
    )
    aci_h11["fst_iv_vi_modality_pooled_clin_init_ctrl"] = {
        "n_src_clin_mal": int(((src_cal["modality"].astype(str).str.upper() == "CLINICAL") & (src_cal["malignancy_binary"] == 1)).sum()),
        "result": fst46_mod_pooled_ctrl,
    }
    aci_8var_h11 = _eval_head11_aci_8variant_ablation(src_cal, tb_all)

    # ==========================================================================
    # 5/7 VLM-500: PRIMARY p_mal11_ak1 ABSTENTION ZONE (EXACT m=18), MEL/KC, LLAMA MASS
    # ==========================================================================
    print("5/7 Computing primary p_mal11_ak1 VLM-500 abstention zone (exact m=18), Mel/KC breakdown, & Llama mass...", flush=True)
    pool = pd.read_parquet(PROC / "vlm500_pool.parquet")
    pool_uids = pool["lesion_uid"].astype(str).to_numpy()
    pool_y = pool["malignancy_binary"].to_numpy(int)
    pool_pids = pool["patient_uid"].astype(str).to_numpy()

    lora_orig = pd.read_parquet(P2_DIR / "vlm500_natcomm_lora_medgemma4b.parquet").set_index("lesion_uid")
    lora_orig["orig_logit"] = lora_orig["logp_yes_P1"] - lora_orig["logp_no_P1"]
    par_df = pd.read_parquet(P2_DIR / "vlm500_medgemma4b_res_mod_parity.parquet")
    lora_fm = par_df[par_df["condition"] == "lora_mg4_448_fixedmod"].set_index("lesion_uid")

    per_arch_intercept: dict[str, Any] = {}
    for ds, g in pool.groupby("source_dataset"):
        uids_ds = g["lesion_uid"].astype(str).to_numpy()
        yds = g["malignancy_binary"].to_numpy(int)
        s_or = lora_orig.loc[uids_ds, "p_P1_cal"].to_numpy(float)
        s_fm = lora_fm.loc[uids_ds, "p_mal"].to_numpy(float)
        dl = float((lora_fm.loc[uids_ds, "logit_diff"] - lora_orig.loc[uids_ds, "orig_logit"]).mean())
        per_arch_intercept[str(ds)] = {
            "n": int(len(g)),
            "n_mal": int(yds.sum()),
            "prev": float(yds.mean()),
            "orig_448_auroc": float(roc_auc_score(yds, s_or)) if len(np.unique(yds)) == 2 else float("nan"),
            "fixedmod_448_auroc": float(roc_auc_score(yds, s_fm)) if len(np.unique(yds)) == 2 else float("nan"),
            "delta_auroc": float(roc_auc_score(yds, s_fm) - roc_auc_score(yds, s_or)) if len(np.unique(yds)) == 2 else float("nan"),
            "mean_logit_shift": dl,
        }

    # Strict per-archive Mondrian Cluster-Max abstention mask on PRIMARY p_mal11_ak1 (fst_derm=False)
    cm_q: dict[tuple[str, str], tuple[float, float]] = {}
    for (ds, bk), g in cal_df.groupby(["source_dataset", "stratum_key"]):
        mal_g = g[g["malignancy_binary"] == 1].groupby("patient_uid")["p_mal11_ak1"].min()
        ben_g = g[g["malignancy_binary"] == 0].groupby("patient_uid")["p_mal11_ak1"].max()
        sm = 1.0 - mal_g.to_numpy(float)
        sb = ben_g.to_numpy(float)
        cm_q[(str(ds), str(bk))] = (_vovk_q(sm, 0.05), _vovk_q(sb, 0.15))

    pool_h11 = pool.merge(
        test_df[["lesion_uid", "stratum_key", "r_rho10_ak1", "p_mal11_ak1", "l_mel_eq"]],
        on="lesion_uid",
        how="left",
    )
    assert pool_h11["p_mal11_ak1"].notna().all(), "Missing Head-11 scores for VLM-500!"
    abst_per_arch = np.zeros(len(pool_h11), dtype=bool)
    for i, r in enumerate(pool_h11.itertuples(index=False)):
        q1, q0 = cm_q.get((str(r.source_dataset), str(r.stratum_key)), (1.0, 1.0))
        s = float(r.p_mal11_ak1)
        in_m = (1.0 - s) <= q1
        in_b = s <= q0
        abst_per_arch[i] = (in_m == in_b)

    c_df = pd.read_parquet(P2_DIR / "vlm500_natcomm_construct_bf16.parquet")
    cot_df = pd.read_parquet(P2_DIR / "vlm500_natcomm_cot500_bf16.parquet")
    zs_df = pd.read_parquet(P2_DIR / "vlm500_natcomm_zeroshot_encoders.parquet")

    # EXACT m = 18 unique adjudicators (duplicate lora_mg4_orig448 REMOVED!)
    adjudicators: dict[str, np.ndarray] = {
        "zs_dermlip_panderm": zs_df[zs_df["model_tag"] == "dermlip_panderm_zeroshot"].set_index("lesion_uid").loc[pool_uids, "p_zeroshot_mal"].to_numpy(float),
        "zs_dermfm_zero": zs_df[zs_df["model_tag"] == "dermfm_zero_zeroshot"].set_index("lesion_uid").loc[pool_uids, "p_zeroshot_mal"].to_numpy(float),
        "lora_mg4_448_fixedmod": lora_fm.loc[pool_uids, "p_mal"].to_numpy(float),
        "zs_qwen3b_P4": c_df[c_df["model_tag"] == "qwen2_5_vl_3b_instruct"].set_index("lesion_uid").loc[pool_uids, "p_P4_mal_abcde"].to_numpy(float),
        "zs_qwen3b_P2": c_df[c_df["model_tag"] == "qwen2_5_vl_3b_instruct"].set_index("lesion_uid").loc[pool_uids, "p_P2_mal_concise"].to_numpy(float),
        "zs_qwen3b_P1": c_df[c_df["model_tag"] == "qwen2_5_vl_3b_instruct"].set_index("lesion_uid").loc[pool_uids, "p_P1_mal_aligned"].to_numpy(float),
        "zs_mg27b_P2": c_df[c_df["model_tag"] == "medgemma_27b_it"].set_index("lesion_uid").loc[pool_uids, "p_P2_mal_concise"].to_numpy(float),
        "zs_mg27b_P1": c_df[c_df["model_tag"] == "medgemma_27b_it"].set_index("lesion_uid").loc[pool_uids, "p_P1_mal_aligned"].to_numpy(float),
        "zs_mg27b_cot": cot_df[cot_df["model_tag"] == "medgemma_27b_it_cot"].set_index("lesion_uid").loc[pool_uids, "p_cot_P1"].to_numpy(float),
        "zs_qwen32b_P4": c_df[c_df["model_tag"] == "qwen2_5_vl_32b"].set_index("lesion_uid").loc[pool_uids, "p_P4_mal_abcde"].to_numpy(float),
        "zs_qwen32b_P1": c_df[c_df["model_tag"] == "qwen2_5_vl_32b"].set_index("lesion_uid").loc[pool_uids, "p_P1_mal_aligned"].to_numpy(float),
        "zs_qwen32b_cot": cot_df[cot_df["model_tag"] == "qwen2_5_vl_32b_cot"].set_index("lesion_uid").loc[pool_uids, "p_cot_P1"].to_numpy(float),
        "zs_mg4b_P4": c_df[c_df["model_tag"] == "medgemma_4b_it"].set_index("lesion_uid").loc[pool_uids, "p_P4_mal_abcde"].to_numpy(float),
        "zs_mg4b_P1": c_df[c_df["model_tag"] == "medgemma_4b_it"].set_index("lesion_uid").loc[pool_uids, "p_P1_mal_aligned"].to_numpy(float),
        "zs_mg4b_cot": cot_df[cot_df["model_tag"] == "medgemma_4b_it_cot"].set_index("lesion_uid").loc[pool_uids, "p_cot_P1"].to_numpy(float),
        "zs_qwen7b_P1": c_df[c_df["model_tag"] == "qwen2_5_vl_7b"].set_index("lesion_uid").loc[pool_uids, "p_P1_mal_aligned"].to_numpy(float),
        "zs_qwen7b_cot": cot_df[cot_df["model_tag"] == "qwen2_5_vl_7b_cot"].set_index("lesion_uid").loc[pool_uids, "p_cot_P1"].to_numpy(float),
        "zs_llama11b_P1": c_df[c_df["model_tag"] == "llama_3_2_11b_vision"].set_index("lesion_uid").loc[pool_uids, "p_P1_mal_aligned"].to_numpy(float),
    }
    assert len(adjudicators) == 18, f"Expected exact m=18 adjudicators, got {len(adjudicators)}"

    def _eval_abst_zone(mask: np.ndarray, zone_name: str, score_col: str = "p_mal11_ak1") -> dict[str, Any]:
        enc_s = pool_h11[score_col].to_numpy(float)
        ym = pool_y[mask]
        pm = pool_pids[mask]
        em = enc_s[mask]
        enc_auc = float(roc_auc_score(ym, em))
        enc_ci = list(_cluster_boot_ci(ym, em, pm, n_boot=2000, seed=42))
        enc_r = rankdata(em) / len(em)
        adj_res: dict[str, Any] = {}
        raw_p_standalone: dict[str, float] = {}
        raw_p_blend: dict[str, float] = {}
        for ak, asc in adjudicators.items():
            am = asc[mask]
            blend = 0.5 * enc_r + 0.5 * (rankdata(am) / len(am))
            t_st = _paired_cluster_boot(ym, am, em, pm, n_boot=2000, seed=42)
            t_bl = _paired_cluster_boot(ym, blend, em, pm, n_boot=2000, seed=42)
            raw_p_standalone[ak] = t_st["boot_p"]
            raw_p_blend[ak] = t_bl["boot_p"]
            adj_res[ak] = {
                "auroc": t_st["auc_a"],
                "delta_vs_enc": t_st["delta"],
                "boot_p_vs_enc": t_st["boot_p"],
                "rank_blend_auroc": t_bl["auc_a"],
                "delta_blend_vs_enc": t_bl["delta"],
                "boot_p_blend_vs_enc": t_bl["boot_p"],
            }
        hp_st = _holm_adjust(raw_p_standalone)
        hp_bl = _holm_adjust(raw_p_blend)
        n_st_better = 0
        n_st_worse = 0
        n_bl_better = 0
        for ak in adjudicators:
            adj_res[ak]["boot_holm_p_vs_enc"] = float(hp_st[ak])
            adj_res[ak]["boot_holm_p_blend_vs_enc"] = float(hp_bl[ak])
            if hp_st[ak] < 0.05 and adj_res[ak]["delta_vs_enc"] > 0:
                n_st_better += 1
            if hp_st[ak] < 0.05 and adj_res[ak]["delta_vs_enc"] < 0:
                n_st_worse += 1
            if hp_bl[ak] < 0.05 and adj_res[ak]["delta_blend_vs_enc"] > 0:
                n_bl_better += 1
        return {
            "zone_name": zone_name,
            "score_col": score_col,
            "n_adjudicators": len(adjudicators),
            "n_abst": int(mask.sum()),
            "n_mal": int(ym.sum()),
            "encoder_auroc": enc_auc,
            "encoder_ci": enc_ci,
            "n_holm_standalone_better": n_st_better,
            "n_holm_standalone_worse": n_st_worse,
            "n_holm_blend_better": n_bl_better,
            "primary_p_test": "patient_cluster_bootstrap_holm",
            "adjudicators": adj_res,
        }

    enc_s_all = pool_h11["p_mal11_ak1"].to_numpy(float)
    sgkf5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    in1_5 = np.zeros(len(pool_y), dtype=bool)
    in0_5 = np.zeros(len(pool_y), dtype=bool)
    for ci, ti in sgkf5.split(np.zeros(len(pool_y)), pool_y, groups=pool_pids):
        sm = 1.0 - enc_s_all[ci][pool_y[ci] == 1]
        sb = enc_s_all[ci][pool_y[ci] == 0]
        q1 = _vovk_q(sm, 0.05)
        q0 = _vovk_q(sb, 0.15)
        in1_5[ti] = (1.0 - enc_s_all[ti]) <= q1
        in0_5[ti] = enc_s_all[ti] <= q0
    abst_5fold = (in1_5 & in0_5) | ((~in1_5) & (~in0_5))

    abst_per_archive_res = _eval_abst_zone(abst_per_arch, "strict_per_archive_mondrian_cluster_max_p_mal11_ak1", "p_mal11_ak1")
    abst_5fold_res = _eval_abst_zone(abst_5fold, "pooled_vlm500_5fold_cv_reference_p_mal11_ak1", "p_mal11_ak1")

    # VLM Mel-vs-Ben & KC-vs-Ben breakdown + Yes/No token probability mass audit
    vlm_mel_kc = _eval_vlm_mel_vs_kc(pool_h11, c_df, zs_df, lora_fm)
    yesno_mass_audit: dict[str, Any] = {}
    for mtag, g in c_df.groupby("model_tag"):
        m_arr = g["mass_P1_mal_aligned"].to_numpy(float)
        yesno_mass_audit[str(mtag)] = {
            "median": float(np.median(m_arr)),
            "q25": float(np.percentile(m_arr, 25)),
            "q75": float(np.percentile(m_arr, 75)),
            "mean": float(np.mean(m_arr)),
            "pct_below_0_90": float(100.0 * np.mean(m_arr < 0.90)),
        }

    # ==========================================================================
    # 6/7 UNIFYING MAIN-TEXT FST DECOMPOSITION & QUARANTINED SUPPL DIAGNOSTICS
    # ==========================================================================
    print("6/7 Computing 2x2 FST decomposition, Suppl. Table 6a geometry/probes, explicit-ID & metadata-masking checks...", flush=True)
    fst_decomp = _eval_modality_ontology_fst_decomp(h11, test_df)
    suppl_geom = _eval_suppl_geometry_and_nonlinear_probes(h11, test_df)

    # Explicit-patient-ID accounting
    test_missing_pid_pct = float(100.0 * (~test_df["source_dataset"].isin(EXPLICIT_PID_DS)).mean())
    all_missing_pid_pct = float(100.0 * (~mi["source_dataset"].isin(EXPLICIT_PID_DS)).mean())

    # Cached inference-time Tier-A metadata-masking check
    meta_mask_pq = FF_DIR / "tier_a_metadata_masking.parquet"
    tier_a_meta_mask: dict[str, Any] = {"available": False}
    if meta_mask_pq.exists():
        mm_df = pd.read_parquet(meta_mask_pq)
        y_mm = mm_df["malignancy_binary"].to_numpy(int)
        p_mm = mm_df["patient_uid"].astype(str).to_numpy()
        t_h11 = _paired_cluster_boot(y_mm, mm_df["p_mal11_ddi_masked"].to_numpy(float), mm_df["p_mal11_orig"].to_numpy(float), p_mm, n_boot=2000, seed=42)
        t_bin = _paired_cluster_boot(y_mm, mm_df["p_bin_ddi_masked"].to_numpy(float), mm_df["p_bin_orig"].to_numpy(float), p_mm, n_boot=2000, seed=42)
        by_ds_mm = {}
        for ds in ("milk10k", "bald", "derm7pt", "pad_ufes_20"):
            sub = mm_df[mm_df["source_dataset"] == ds]
            ys = sub["malignancy_binary"].to_numpy(int)
            ps = sub["patient_uid"].astype(str).to_numpy()
            tds = _paired_cluster_boot(ys, sub["p_mal11_ddi_masked"].to_numpy(float), sub["p_mal11_orig"].to_numpy(float), ps, n_boot=2000, seed=42)
            by_ds_mm[ds] = {
                "n": int(len(sub)),
                "orig_auroc": tds["auc_b"],
                "ddi_masked_auroc": tds["auc_a"],
                "delta": tds["delta"],
                "boot_p": tds["boot_p"],
            }
        tier_a_meta_mask = {
            "available": True,
            "n_tier_a_test": int(len(mm_df)),
            "head11_overall": {
                "orig_auroc": t_h11["auc_b"],
                "ddi_masked_auroc": t_h11["auc_a"],
                "delta": t_h11["delta"],
                "delta_ci": [t_h11["delta_ci_lo"], t_h11["delta_ci_hi"]],
                "boot_p": t_h11["boot_p"],
            },
            "binary_overall": {
                "orig_auroc": t_bin["auc_b"],
                "ddi_masked_auroc": t_bin["auc_a"],
                "delta": t_bin["delta"],
                "boot_p": t_bin["boot_p"],
            },
            "by_archive_head11": by_ds_mm,
        }

    # ==========================================================================
    # 7/7 WRITE CLEAN, PURGED paper_stats_verified.json (bootstrap_resamples=2000)
    # ==========================================================================
    print("7/7 Writing unified, purged paper_stats_verified.json...", flush=True)
    pstats = json.loads((PROC / "paper_stats_verified.json").read_text(encoding="utf-8"))
    pstats["bootstrap_resamples"] = 2000

    for stale_k in ("backbones", "draft15_forensic_audits", "draft25_audits"):
        pstats.pop(stale_k, None)
    if "natcomm_phase2" in pstats:
        pstats["natcomm_phase2"].pop("nested120_gemini_clean_audit", None)
        pstats["natcomm_phase2"].pop("post_cutoff_2025_contamination_audit", None)

    pstats["final_freeze"] = {
        "schema_version": "final_freeze_v2_npj_lock",
        "primary_model": "head11",
        "primary_p_test": "patient_cluster_bootstrap_holm",
        "bootstrap_resamples": 2000,
        "fst_stratified_dermoscopy_enabled": False,
        "val_temp_split_n": 746,
        "oos_accounting": {
            "train_oos_retained": int(((mi["split"] == "train") & (mi["anatomical_domain"] == "OUT_OF_SCOPE_NAIL_MUCOSAL")).sum()),
            "val_oos_in_880": int(((mi["split"] == "val") & (mi["anatomical_domain"] == "OUT_OF_SCOPE_NAIL_MUCOSAL")).sum()),
            "val_total_early_stop": int((mi["split"] == "val").sum()),
            "val_clean_overlap_free": 746,
            "missing_explicit_pid_test_pct": test_missing_pid_pct,
            "missing_explicit_pid_all_pct": all_missing_pid_pct,
        },
        "five_arm_causal_ablation": causal_ablation,
        "unified_crc_and_dca": unified_crc_dca,
        "suppl_table1a_head11_site_cal": h11_site_cal_ak1["cohorts"],
        "suppl_table2a_head11_by_archive": h11_site_cal_ak1["by_archive"],
        "suppl_table1b_ak0_head11_site_cal": h11_site_cal_ak0,
        "exact_dunn_100draw": {
            "binary_base": dunn_exact_bin,
            "head11_crc_rho10_w10": dunn_exact_crc,
        },
        "fst_modality_ontology_decomposition": fst_decomp,
        "suppl_geometry_and_nonlinear_probes": suppl_geom,
        "tier_a_metadata_masking_check": tier_a_meta_mask,
        "pillar2_head11_unified": {
            "provenance": "head11",
            "table2b_head11": wcp_h11_all["table2b_head11"],
            "suppl_table4a_lowdim_head11": wcp_h11_all["suppl_table4a_lowdim_head11"],
            "lscp_head11_recalibrated": lscp_h11_recal,
            "nexcp_head11": nexcp_h11,
            "lowshot_head11": lowshot_h11,
            "aci_and_stratified_dr_head11": aci_h11,
            "suppl_table4c_head11_8var_aci": aci_8var_h11,
        },
        "vlm500_clean": {
            "lora_mg4_per_archive_intercept_shift": per_arch_intercept,
            "abstention_per_archive_mondrian": abst_per_archive_res,
            "abstention_5fold_reference": abst_5fold_res,
            "mel_vs_kc_breakdown": vlm_mel_kc,
            "yesno_token_mass_audit": yesno_mass_audit,
        },
    }
    (PROC / "paper_stats_verified.json").write_text(json.dumps(pstats, indent=2), encoding="utf-8")
    print("\n=== FINAL FREEZE V2 (NPJ LOCK) UNIFIED PIPELINE COMPLETE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
