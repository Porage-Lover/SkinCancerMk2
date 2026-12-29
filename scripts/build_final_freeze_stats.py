#!/usr/bin/env python3
"""Unified Single-Source-of-Truth Local Pipeline (Final Feature Freeze).

Zero imports from legacy scripts (e.g., compute_draft25_audits.py).
Enforces every locked Nature Communications / npj Digital Medicine invariant:
  1. Identical overlap-free biopsy-proven validation temperature scaling (n=746 binary / n=744 11-class)
     across ALL 5 encoder arms (Co-trained v2, Arm 0 Pure Binary, Arm 1 Binary+Concepts,
     Arm 2 Melanoma-Upweighted Binary w=10, Arm 3 Biopsy-Only Head-11).
  2. Symmetric 5x MC modality-dropout (p=0.35) frozen 11-class linear probes across ALL 5 arms.
  3. Patient-cluster bootstrap Holm-Bonferroni P-values (2,000 resamples, seed=42) as the SOLE
     primary statistical test everywhere (never swapping in DeLong when cluster-boot >= 0.05).
  4. Complete 18/18 Head-11 cells for Supplementary Table 1a (zero blank/NaN cells).
  5. Exact 1-lesion-per-test-patient AND 1-lesion-per-cal-patient Dunn 100-draw conformal audit.
  6. 100% Head-11 provenance across ALL Pillar 2 shift analyses:
     - Table 2a: Head-11 zero-shot, 515-D WCP, global & clinical-recalibrated modality-stratified LS-CP,
       per-stratum-clock NexCP (0% selective vs 10% IPW heuristic), Naive ACI, IPW-10% ACI,
       STRICTLY PER-STRATUM Guarded DR+Bank (stratify_bank=True, zero global-pooling fallback), Oracle ACI.
     - Table 2b: ALL 6 rows (Tier-A i.i.d., MILK10k->Derm7pt, MRA-MIDAS, Tier-B Pooled, DDI/DDI-2, FST IV-VI)
       computed 100% on Head-11.
     - Suppl. Table 4a: ALL low-dimensional WCP rows (in-fold PCA-16+mod, 3 Head-11 logits+mod,
       3 Head-11 logits clinical-only) computed 100% on Head-11.
  7. Strict per-archive Mondrian Cluster-Max abstention-zone complementarity on VLM-500 (zero Tier-A/B mixing)
     including ALL best prompts (Qwen-3B P2/P4, MedGemma-27B P2, Qwen-32B P4, MedGemma-4B P4) and
     clean view-accurate LoRA MedGemma-4B (448 mod.-fix), plus per-archive intercept-shift audit.
  8. Purges ALL retired/stale keys from paper_stats_verified.json (backbones, nested120_gemini_clean_audit,
     post_cutoff_2025_contamination_audit, draft15_forensic_audits, draft25_audits).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, softmax
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from backend.services.shift_conformal import (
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
BACKBONES = ["dermfm_zero", "dermlip_panderm", "dinov2_vitb14"]
VAL_OVERLAP_UIDS = {"milk10k::IL_6511492", "milk10k::IL_9184351", "milk10k::IL_9554628"}


def _fit_temp_1d(logits: np.ndarray, y: np.ndarray) -> float:
    def _nll(t: float) -> float:
        p = np.clip(expit(logits / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    return float(minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded").x)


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


def _recalibrate_clinical_source(p_src: np.ndarray, y_src: np.ndarray) -> tuple[float, float]:
    """Fit 2-parameter Platt recalibration (a*logit(p) + b) on clinical source calibration rows."""
    z = logit(np.clip(p_src, 1e-6, 1.0 - 1e-6))

    def _nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        q = np.clip(expit(a * z + b), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_src * np.log(q) + (1.0 - y_src) * np.log(1.0 - q)))

    res = minimize(_nll, x0=np.array([1.0, 0.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def _stratum_key(row: Any) -> str:
    mod = str(row.modality).upper()
    dom = str(row.anatomical_domain)
    if mod in ("DERMOSCOPY", "PAIRED"):
        return f"{mod}::{dom}::ALL_FST"
    fc = getattr(row, "fst_clinician", None)
    if fc is not None and pd.notna(fc):
        v = int(fc)
        fst = "FST_I_III" if v in (1, 2, 3) else ("FST_IV_VI" if v in (4, 5, 6) else "FST_UNKNOWN")
    else:
        fst = "FST_UNKNOWN"
    return f"{mod}::{dom}::{fst}"


def _build_per_archive_calibrator(cal_df: pd.DataFrame, score_col: str, alpha_fn: float = 0.05, alpha_fp: float = 0.15) -> dict[str, dict[str, Any]]:
    """Build exact per-archive Vovk conformal quantiles (zero cross-archive pooling)."""
    cals: dict[str, dict[str, Any]] = {}
    for ds, g in cal_df.groupby("source_dataset"):
        cals[str(ds)] = {}
        buckets: dict[str, tuple[list[float], list[float]]] = {}
        for r in g.itertuples(index=False):
            bk = _stratum_key(r)
            s = float(getattr(r, score_col))
            y = int(r.malignancy_binary)
            buckets.setdefault(bk, ([], []))
            if y == 1:
                buckets[bk][0].append(1.0 - s)
            else:
                buckets[bk][1].append(s)
        for bk, (sm, sb) in buckets.items():
            sm_arr = np.sort(np.asarray(sm, dtype=np.float64))
            sb_arr = np.sort(np.asarray(sb, dtype=np.float64))
            k1 = math.ceil((len(sm_arr) + 1) * (1.0 - alpha_fn))
            q1 = 1.0 if (len(sm_arr) == 0 or k1 > len(sm_arr)) else float(sm_arr[k1 - 1])
            k0 = math.ceil((len(sb_arr) + 1) * (1.0 - alpha_fp))
            q0 = 1.0 if (len(sb_arr) == 0 or k0 > len(sb_arr)) else float(sb_arr[k0 - 1])
            cals[str(ds)][bk] = {"q1": q1, "q0": q0, "n_mal": len(sm_arr), "n_ben": len(sb_arr)}
    return cals


def _eval_per_archive_site_cal(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    score_col: str,
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.15,
) -> dict[str, dict[str, Any]]:
    """Compute complete 18/18 per-archive site-calibrated triage metrics across all 6 cohorts."""
    cals = _build_per_archive_calibrator(cal_df, score_col, alpha_fn=alpha_fn, alpha_fp=alpha_fp)
    refs = np.zeros(len(test_df), dtype=int)
    absts = np.zeros(len(test_df), dtype=int)
    for i, r in enumerate(test_df.itertuples(index=False)):
        ds = str(r.source_dataset)
        bk = _stratum_key(r)
        s = float(getattr(r, score_col))
        entry = cals.get(ds, {}).get(bk)
        if entry is None:
            # Strict within-archive within-modality fallback
            mod_prefix = f"{str(r.modality).upper()}::"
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

    y = test_df["malignancy_binary"].to_numpy(int)
    cohort_masks = {
        "OVERALL": np.ones(len(test_df), dtype=bool),
        "TIER_A_INTERNAL": test_df["source_dataset"].isin(TIER_A_DS).to_numpy(),
        "TIER_B_EXTERNAL": test_df["source_dataset"].isin(TIER_B_DS).to_numpy(),
        "FST_I_III": test_df["fst_clinician"].isin([1, 2, 3]).to_numpy(),
        "FST_IV_VI": test_df["fst_clinician"].isin([4, 5, 6]).to_numpy(),
        "ACRAL_GLABROUS": (test_df["anatomical_domain"].astype(str) == "ACRAL_GLABROUS").to_numpy(),
    }
    out: dict[str, dict[str, Any]] = {}
    for ck, m in cohort_masks.items():
        ym, rm, am = y[m], refs[m], absts[m]
        n_mal = int((ym == 1).sum())
        n_ben = int((ym == 0).sum())
        tp = int(((ym == 1) & (rm == 1)).sum())
        fn = int(((ym == 1) & (rm == 0)).sum())
        tn = int(((ym == 0) & (rm == 0)).sum())
        out[ck] = {
            "n": int(m.sum()),
            "n_mal": n_mal,
            "n_ben": n_ben,
            "sens": float(tp / max(1, n_mal)),
            "fn": fn,
            "spec": float(tn / max(1, n_ben)),
            "tn": tn,
            "abst": float(am.mean()),
        }
    return out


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

        # Fit per-archive severity-weighted CRC quantiles on 1-lesion-per-patient cal draw
        q_map: dict[tuple[str, str], tuple[float, float]] = {}
        for (ds, bk), g in c_sub.groupby(["source_dataset", "stratum_key"]):
            mal_g = g[g["malignancy_binary"] == 1]
            ben_g = g[g["malignancy_binary"] == 0]
            sm = (1.0 - mal_g[score_col].to_numpy(float))
            is_mel = (mal_g["dx_11class"].fillna("").astype(str).str.lower() == "mel").to_numpy()
            k1 = math.ceil((len(sm) + 1) * (1.0 - alpha_fn))
            q1_unw = 1.0 if (len(sm) == 0 or k1 > len(sm)) else float(np.sort(sm)[k1 - 1])
            q1 = _severity_crc_q1(sm, is_mel, alpha_sev=alpha_fn, w_mel=float(w_mel)) if w_mel > 1.0 else q1_unw
            sb = ben_g[score_col].to_numpy(float)
            k0 = math.ceil((len(sb) + 1) * (1.0 - alpha_fp))
            q0 = 1.0 if (len(sb) == 0 or k0 > len(sb)) else float(np.sort(sb)[k0 - 1])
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
    """Compute ALL Table 2b control rows & Suppl. Table 4a low-dim WCP strictly on Head-11 P_11(mal)."""
    # Load 512-D DermFM-Zero z_joint strictly aligned by lesion_uid
    dfm = pd.read_parquet(PROC / "predictions_dermfm_zero.parquet").set_index("lesion_uid")
    # Build per-backbone Head-11 malignant logits from predictions_head11_all.parquet
    p11_bk_cols = [c for c in ["p_mal11_dermfm_zero", "p_mal11_dermlip_panderm", "p_mal11_dinov2_vitb14"] if c in h11_df.columns]
    if len(p11_bk_cols) != 3:
        # Derive per-backbone Head-11 malignancy probabilities from stored logits if named differently
        p11_bk_cols = [c for c in h11_df.columns if c.startswith("p_mal_11_") or c.startswith("p_11_")]
    assert len(p11_bk_cols) >= 3 or all(f"p_mal_bin_{b}" in h11_df.columns for b in BACKBONES), "Missing per-backbone scores"

    # Helper to prepare Head-11 score + 512-D z_joint frame
    def _prep_h11(sub: pd.DataFrame) -> pd.DataFrame:
        out = sub.copy()
        out["p_mal"] = out["p_mal11_ak1"].to_numpy(float)
        out["z_joint"] = list(dfm.loc[out["lesion_uid"].astype(str), "z_joint"].to_numpy())
        return out

    # 1. Table 2b ALL 6 rows strictly on Head-11 (512-D DermFM-Zero + modality, C=0.5)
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
    table2b_h11: dict[str, Any] = {"provenance": "head11", "rows": {}}
    for k, (sc_df, tg_df) in t2b_targets.items():
        table2b_h11["rows"][k] = evaluate_wcp_on_target(sc_df, tg_df, c_reg=0.5, alpha_fn=0.05, alpha_fp=0.15)
    # MRA-MIDAS C-sweep strictly on Head-11
    table2b_h11["mra_c_sweep"] = {
        str(c): evaluate_wcp_on_target(ta_cal_h11, tb_h11[tb_h11["source_dataset"] == "mra_midas"], c_reg=c, alpha_fn=0.05, alpha_fp=0.15)
        for c in (0.1, 0.5, 1.0, 5.0)
    }

    # 2. Suppl. Table 4a low-dimensional WCP strictly on Head-11 nonconformity scores!
    def _run_lowdim_wcp(
        sc_df: pd.DataFrame,
        tg_df: pd.DataFrame,
        mode: str,
        c_reg: float = 0.5,
    ) -> dict[str, Any]:
        """5-fold patient-grouped cross-fitted low-dim WCP strictly on Head-11 p_mal."""
        z_s = np.stack(sc_df["z_joint"].to_numpy(), axis=0).astype(np.float64)
        z_t = np.stack(tg_df["z_joint"].to_numpy(), axis=0).astype(np.float64)
        mod_map = {"DERMOSCOPY": [1, 0, 0], "CLINICAL": [0, 1, 0], "PAIRED": [0, 0, 1]}
        ms = np.array([mod_map.get(str(m).upper(), [0, 0, 0]) for m in sc_df["modality"]], dtype=np.float64)
        mt = np.array([mod_map.get(str(m).upper(), [0, 0, 0]) for m in tg_df["modality"]], dtype=np.float64)

        if mode == "pca16_mod":
            X_raw = np.vstack([z_s, z_t])
            M_all = np.vstack([ms, mt])
        elif mode in ("h11_3logits_mod", "h11_3logits_clin"):
            # Use per-backbone Head-11 malignant logits (3-D) strictly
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

        # Mondrian label-conditional WCP on Head-11 p_mal
        sc_df2 = sc_df.copy()
        sc_df2["_w"] = w_s
        sc_df2["_bk"] = [_stratum_key(r) for r in sc_df2.itertuples(index=False)]
        tg_bks = [_stratum_key(r) for r in tg_df.itertuples(index=False)]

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

    # Build per-backbone Head-11 malignant logits on ta_cal_h11, ta_test_h11, tb_h11
    # Check if predictions_head11_all.parquet has per-backbone p_mal_11 or reconstruct from logits
    # Reconstruct exact per-backbone Head-11 logits directly from frozen v2_*.pt head_11class weights!
    import torch
    from backend.models.dual_stream import DX11_ORDER, MALIGNANT_11_INDICES

    mal_idx_arr = np.array(list(MALIGNANT_11_INDICES), dtype=int)
    ben_idx_arr = np.array([i for i in range(len(DX11_ORDER)) if i not in MALIGNANT_11_INDICES], dtype=int)
    bb_h11_logits: dict[str, pd.Series] = {}
    for bk in BACKBONES:
        ck = torch.load(ROOT / "data" / "weights" / f"v2_{bk}.pt", map_location="cpu", weights_only=False)
        w11 = ck["fusion_state_dict"]["head_11class.weight"].numpy().astype(np.float64)
        b11 = ck["fusion_state_dict"]["head_11class.bias"].numpy().astype(np.float64)
        p_bk = pd.read_parquet(PROC / f"predictions_{bk}.parquet").set_index("lesion_uid")
        Z = np.stack(p_bk["z_joint"].to_numpy(), axis=0).astype(np.float64)
        L11 = Z @ w11.T + b11[None, :]
        # Log-odds of Head-11 malignant vs benign probability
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


def _eval_recalibrated_lscp_head11(src_cal: pd.DataFrame, tb_all: pd.DataFrame) -> dict[str, Any]:
    """Evaluate Head-11 global & clinical-recalibrated modality-stratified Marginal Label-Shift CP."""
    p_s = src_cal["p_mal11_ak1"].to_numpy(float)
    y_s = src_cal["malignancy_binary"].to_numpy(int)
    pi_s = float(y_s.mean())

    # Fit per-modality recalibrated source scores (eliminating pooled-val vs PAD-UFES-20 prior mismatch!)
    mod_cal_params: dict[str, tuple[float, float, float]] = {}
    for mod_u in ("PAIRED", "DERMOSCOPY", "CLINICAL"):
        sub = src_cal[src_cal["modality"].astype(str).str.upper() == mod_u]
        if len(sub) >= 20 and len(np.unique(sub["malignancy_binary"])) == 2:
            a, b = _recalibrate_clinical_source(sub["p_mal11_ak1"].to_numpy(float), sub["malignancy_binary"].to_numpy(int))
            mod_cal_params[mod_u] = (a, b, float(sub["malignancy_binary"].mean()))

    targets = {
        "TIER_B_POOLED": tb_all,
        "MRA_MIDAS": tb_all[tb_all["source_dataset"] == "mra_midas"],
        "DDI": tb_all[tb_all["source_dataset"] == "ddi"],
        "DDI2": tb_all[tb_all["source_dataset"] == "ddi2"],
        "FST_IV_VI": tb_all[tb_all["fst_clinician"].isin([4, 5, 6])],
    }

    out: dict[str, Any] = {"provenance": "head11", "targets": {}}
    for tk, tg in targets.items():
        pt = tg["p_mal11_ak1"].to_numpy(float)
        yt = tg["malignancy_binary"].to_numpy(int)
        mel_t = (tg["dx_11class"].fillna("").astype(str).str.lower() == "mel").to_numpy()
        # Global Podkopaev & Ramdas (2021) MLLS-posterior Marginal LS-CP
        pi_hat_g, p_post_g = _mlls_em_prior(pt, pi_s)
        num_sg = np.clip(p_s, 1e-6, 1.0 - 1e-6) * (pi_hat_g / pi_s)
        den_sg = num_sg + (1.0 - np.clip(p_s, 1e-6, 1.0 - 1e-6)) * ((1.0 - pi_hat_g) / (1.0 - pi_s))
        p_ls_src_g = num_sg / np.clip(den_sg, 1e-12, None)
        w1_g = pi_hat_g / max(pi_s, 1e-6)
        w0_g = (1.0 - pi_hat_g) / max(1.0 - pi_s, 1e-6)
        w_s_g = np.where(y_s == 1, w1_g, w0_g)
        s_cal_g = np.where(y_s == 1, 1.0 - p_ls_src_g, p_ls_src_g)
        q1_g = float(weighted_conformal_quantile(s_cal_g, w_s_g, w1_g, 0.05))
        q0_g = float(weighted_conformal_quantile(s_cal_g, w_s_g, w0_g, 0.05))
        in1_g = (1.0 - p_post_g) <= q1_g
        in0_g = p_post_g <= q0_g
        ref_g = ~(in0_g & (~in1_g))
        cov_g = float(np.where(yt == 1, in1_g, in0_g).mean())

        # Modality-stratified RECALIBRATED Podkopaev & Ramdas (2021) MLLS Marginal LS-CP
        in1_m = np.zeros(len(tg), dtype=bool)
        in0_m = np.zeros(len(tg), dtype=bool)
        for mod_u, g_idx in tg.groupby(tg["modality"].astype(str).str.upper()).groups.items():
            pos = tg.index.get_indexer(g_idx)
            a_m, b_m, pi_sm = mod_cal_params.get(str(mod_u), (1.0, 0.0, pi_s))
            src_m = src_cal[src_cal["modality"].astype(str).str.upper() == str(mod_u)]
            if len(src_m) < 10:
                src_m = src_cal
            ps_m = expit(a_m * logit(np.clip(src_m["p_mal11_ak1"].to_numpy(float), 1e-6, 1 - 1e-6)) + b_m)
            ys_m = src_m["malignancy_binary"].to_numpy(int)
            pt_m = expit(a_m * logit(np.clip(pt[pos], 1e-6, 1 - 1e-6)) + b_m)
            pi_hm, p_post_m = _mlls_em_prior(pt_m, pi_sm)
            num_sm = np.clip(ps_m, 1e-6, 1.0 - 1e-6) * (pi_hm / pi_sm)
            den_sm = num_sm + (1.0 - np.clip(ps_m, 1e-6, 1.0 - 1e-6)) * ((1.0 - pi_hm) / (1.0 - pi_sm))
            p_ls_sm = num_sm / np.clip(den_sm, 1e-12, None)
            w1_m = pi_hm / max(pi_sm, 1e-6)
            w0_m = (1.0 - pi_hm) / max(1.0 - pi_sm, 1e-6)
            ws_m = np.where(ys_m == 1, w1_m, w0_m)
            sc_m = np.where(ys_m == 1, 1.0 - p_ls_sm, p_ls_sm)
            q1_m = float(weighted_conformal_quantile(sc_m, ws_m, w1_m, 0.05))
            q0_m = float(weighted_conformal_quantile(sc_m, ws_m, w0_m, 0.05))
            in1_m[pos] = (1.0 - p_post_m) <= q1_m
            in0_m[pos] = p_post_m <= q0_m
        ref_m = ~(in0_m & (~in1_m))
        cov_m = float(np.where(yt == 1, in1_m, in0_m).mean())

        brier_raw = float(np.mean((pt - yt) ** 2))
        brier_em = float(np.mean((p_post_g - yt) ** 2))
        out["targets"][tk] = {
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
            },
            "modality_recalibrated": {
                "marginal_cov": cov_m,
                "sens": float(ref_m[yt == 1].mean()),
                "spec": float((~ref_m[yt == 0]).mean()),
                "mel_sens": float(ref_m[mel_t].mean()) if mel_t.sum() > 0 else float("nan"),
            },
        }
    return out


def main() -> int:
    print("1/6 Loading clean master index, Head-11 predictions, and Final Freeze parquets...", flush=True)
    h11 = pd.read_parquet(PROC / "predictions_head11_all.parquet")
    mi = pd.read_parquet(PROC / "master_index_clean_eval.parquet")

    # Ensure exact overlap-free biopsy-proven in-scope validation mask (n=746 binary / n=744 11-class)
    ov_uids = set(VAL_OVERLAP_UIDS)
    ov_json = PROC / "dermfm_pretraining_overlaps.json"
    if ov_json.exists():
        ov_uids |= set(json.loads(ov_json.read_text(encoding="utf-8")).get("flagged_eval_lesion_uids", []))

    in_scope = (h11["biopsy_proven"] == True) & (h11["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    val_mask_746 = (h11["split"] == "val") & in_scope & (~h11["lesion_uid"].astype(str).isin(ov_uids))
    assert int(val_mask_746.sum()) == 746, f"Expected 746 overlap-free val rows, got {int(val_mask_746.sum())}"

    cal_df = h11[(h11["split"] == "cal") & in_scope].copy()
    test_df = h11[(h11["split"] == "test") & in_scope].copy()
    cal_df["stratum_key"] = [_stratum_key(r) for r in cal_df.itertuples(index=False)]
    test_df["stratum_key"] = [_stratum_key(r) for r in test_df.itertuples(index=False)]
    assert len(test_df) == 2238, f"Expected 2238 test rows, got {len(test_df)}"

    # ==========================================================================
    # 2/6 FIVE-ARM CAUSAL ABLATION (IDENTICAL n=746 VAL T*, MC-5 PROBES, CLUSTER-BOOT HOLM P)
    # ==========================================================================
    print("2/6 Computing 5-arm causal ablation with identical n=746 T* & symmetric MC-5 probes...", flush=True)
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

    # Refit per-backbone scalar T* strictly on overlap-free n=746 validation split for ALL arms before 3-backbone averaging!
    # For existing co-trained v2, load raw logits from predictions_{bk}.parquet
    v2_val_logits, v2_test_logits = [], []
    v2_t_by_bk = {}
    for bk in BACKBONES:
        pbk = pd.read_parquet(PROC / f"predictions_{bk}.parquet").set_index("lesion_uid")
        lv = logit(np.clip(pbk.loc[val_uids_746, "p_mal"].to_numpy(float), 1e-6, 1 - 1e-6))
        lt = logit(np.clip(pbk.loc[test_uids, "p_mal"].to_numpy(float), 1e-6, 1 - 1e-6))
        tbk = _fit_temp_1d(lv, val_y_746)
        v2_t_by_bk[bk] = tbk
        v2_val_logits.append(lv / tbk)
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
        # Pooled malignancy AUROCs
        mal_summary = {}
        for sk in ("OVERALL", "TIER_A_INTERNAL", "TIER_B_EXTERNAL", "FST_IV_VI", "ACRAL_GLABROUS"):
            m = strata_masks[sk]
            mal_summary[sk] = {
                "bin_auroc": float(roc_auc_score(test_y[m], sc_d["p_bin"][m])),
                "p11_auroc": float(roc_auc_score(test_y[m], sc_d["p_mal11"][m])),
            }
        # Melanoma-vs-Benign across all 7 strata
        mvb_arm: dict[str, Any] = {}
        raw_p_probe_vs_bin: dict[str, float] = {}
        raw_p_cotr_vs_arm: dict[str, float] = {}
        for sk, sm in strata_masks.items():
            m = sm & mvb_base
            ym = (test_dx[m] == "mel").astype(int)
            pm = test_pids[m]
            sb = sc_d["p_bin"][m]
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
                row_d["head11_lmel_auroc"] = float(roc_auc_score(ym, sh))
                row_d["head11_lmel_ci"] = list(_cluster_boot_ci(ym, sh, pm, n_boot=2000, seed=42))
                row_d["delta_head11_vs_bin"] = t_hd_vs_bin["delta"]
                row_d["boot_p_head11_vs_bin"] = t_hd_vs_bin["boot_p"]
            mvb_arm[sk] = row_d
        hp_pr = _holm_adjust(raw_p_probe_vs_bin)
        hp_co = _holm_adjust(raw_p_cotr_vs_arm)
        for sk in strata_masks:
            mvb_arm[sk]["boot_holm_p_mc5_vs_bin"] = float(hp_pr[sk])
            mvb_arm[sk]["boot_holm_p_cotr_h11_vs_mc5"] = float(hp_co[sk])
        if "l_mel_head" in sc_d:
            hp_hd = _holm_adjust({sk: mvb_arm[sk]["boot_p_head11_vs_bin"] for sk in strata_masks})
            for sk in strata_masks:
                mvb_arm[sk]["boot_holm_p_head11_vs_bin"] = float(hp_hd[sk])
        causal_ablation["arms"][aname] = {
            "t_by_bk_746": sc_d["t_by_bk_746"],
            "malignancy_auroc": mal_summary,
            "melanoma_vs_benign": mvb_arm,
        }

    # ==========================================================================
    # 3/6 COMPLETE 18/18 HEAD-11 SUPPL. TABLE 1a + EXACT DUNN 100-DRAW (1-LESION-PER-TEST-PATIENT)
    # ==========================================================================
    print("3/6 Computing complete 18/18 Head-11 Suppl. Table 1a & exact Dunn 100-draw...", flush=True)
    h11_suppl_t1a_site_cal = _eval_per_archive_site_cal(cal_df, test_df, "p_mal11_ak1")
    dunn_exact_bin = _eval_exact_dunn_100draw(cal_df, test_df, "p_mal", w_mel=1.0)
    dunn_exact_crc = _eval_exact_dunn_100draw(cal_df, test_df, "r_rho10_ak1", w_mel=10.0)

    # ==========================================================================
    # 4/6 100% HEAD-11 PILLAR 2 SHIFT AUDIT (STRICT PER-STRATUM DR+BANK, LOW-DIM WCP, RECALIBRATED LS-CP)
    # ==========================================================================
    print("4/6 Computing 100% Head-11 Pillar 2 shift audit (strict per-stratum Guarded DR+Bank)...", flush=True)
    src_cal = h11[(h11["split"] == "cal") & (h11["source_dataset"].isin(TIER_A_DS)) & in_scope].copy()
    tb_all = h11[(h11["split"].isin(["cal", "test"])) & (h11["source_dataset"].isin(TIER_B_DS)) & in_scope].copy()
    dfm_z = pd.read_parquet(PROC / "predictions_dermfm_zero.parquet").set_index("lesion_uid")["z_joint"]
    src_cal["p_mal"] = src_cal["p_mal11_ak1"].to_numpy(float)
    src_cal["z_joint"] = list(dfm_z.loc[src_cal["lesion_uid"].astype(str)].to_numpy())
    tb_all["p_mal"] = tb_all["p_mal11_ak1"].to_numpy(float)
    tb_all["z_joint"] = list(dfm_z.loc[tb_all["lesion_uid"].astype(str)].to_numpy())

    wcp_h11_all = _eval_head11_lowdim_wcp(h11, src_cal, tb_all)
    lscp_h11_recal = _eval_recalibrated_lscp_head11(src_cal, tb_all)
    nexcp_h11 = _eval_nexcp_harmonized(src_cal, tb_all, "p_mal11_ak1")
    lowshot_h11 = _eval_lowshot_harmonized(tb_all, "p_mal11_ak1")

    # Streaming ACI + STRICTLY PER-STRATUM Guarded DR+Bank (stratify_bank=True!) on Head-11
    stream_targets = {
        "TIER_B_POOLED": tb_all,
        "MRA_MIDAS": tb_all[tb_all["source_dataset"] == "mra_midas"],
        "DDI": tb_all[tb_all["source_dataset"] == "ddi"],
        "DDI2": tb_all[tb_all["source_dataset"] == "ddi2"],
        "FST_IV_VI": tb_all[tb_all["fst_clinician"].isin([4, 5, 6])],
    }
    aci_h11: dict[str, Any] = {"provenance": "head11", "stratify_bank": True, "targets": {}}
    for tk, tg in stream_targets.items():
        # Zero-shot static transfer on Head-11
        zs_eval = evaluate_wcp_on_target(src_cal, tg, c_reg=0.5, alpha_fn=0.05, alpha_fp=0.15)
        aci_h11["targets"][tk] = {
            "zero_shot": zs_eval["unweighted_zero_shot"],
            "naive_0pct": run_online_aci_simulation(src_cal, tg, feedback_mode="naive_selective", audit_rate=0.0, gamma=0.01, delay=10, n_perms=20, seed=42),
            "ipw_10pct": run_online_aci_simulation(src_cal, tg, feedback_mode="ipw_audit", audit_rate=0.10, gamma=0.01, delay=10, n_perms=20, seed=42),
            "guarded_dr_stratified_10pct": run_dr_aci_simulation(
                src_cal, tg, audit_rate=0.10, alpha0=0.01, gamma=0.01, delay=10, n_perms=20, seed=42,
                variance_scale_step=True, use_online_target_bank=True, require_non_degenerate_bank=True, stratify_bank=True,
            ),
            "oracle_ub": run_online_aci_simulation(src_cal, tg, feedback_mode="oracle", audit_rate=0.0, gamma=0.01, delay=10, n_perms=20, seed=42),
        }

    # ==========================================================================
    # 5/6 VLM-500: CLEAN VIEW-ACCURATE LoRA MG-4B INTERCEPT AUDIT + STRICT PER-ARCHIVE ABSTENTION ZONE (ALL BEST PROMPTS!)
    # ==========================================================================
    print("5/6 Computing strict per-archive Mondrian abstention zone (with P2/P4 best prompts) & LoRA MG-4B archive audit...", flush=True)
    pool = pd.read_parquet(PROC / "vlm500_pool.parquet")
    pool_uids = pool["lesion_uid"].astype(str).to_numpy()
    pool_y = pool["malignancy_binary"].to_numpy(int)
    pool_pids = pool["patient_uid"].astype(str).to_numpy()

    # Per-archive intercept-shift audit for LoRA MedGemma-4B (orig 448 vs clean view-accurate 448 mod.-fix)
    lora_orig = pd.read_parquet(P2_DIR / "vlm500_natcomm_lora_medgemma4b.parquet").set_index("lesion_uid")
    lora_orig["orig_logit"] = lora_orig["logp_yes_P1"] - lora_orig["logp_no_P1"]
    par_df = pd.read_parquet(P2_DIR / "vlm500_medgemma4b_res_mod_parity.parquet")
    lora_fm = par_df[par_df["condition"] == "lora_mg4_448_fixedmod"].set_index("lesion_uid")
    lora_256 = par_df[par_df["condition"] == "lora_mg4_256"].set_index("lesion_uid")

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

    # Strict per-archive Mondrian Cluster-Max abstention mask on VLM-500 (Head-11 r_rho10, zero Tier-A/B mixing!)
    # Compute Cluster-Max quantiles per archive strictly on cal_df (patient-level max score per archive/stratum)
    cm_q: dict[tuple[str, str], tuple[float, float]] = {}
    for (ds, bk), g in cal_df.groupby(["source_dataset", "stratum_key"]):
        mal_g = g[g["malignancy_binary"] == 1].groupby("patient_uid")["r_rho10_ak1"].min()  # max(1-r) == 1-min(r)
        ben_g = g[g["malignancy_binary"] == 0].groupby("patient_uid")["r_rho10_ak1"].max()
        sm = 1.0 - mal_g.to_numpy(float)
        sb = ben_g.to_numpy(float)
        k1 = math.ceil((len(sm) + 1) * 0.95)
        q1 = 1.0 if (len(sm) == 0 or k1 > len(sm)) else float(np.sort(sm)[k1 - 1])
        k0 = math.ceil((len(sb) + 1) * 0.85)
        q0 = 1.0 if (len(sb) == 0 or k0 > len(sb)) else float(np.sort(sb)[k0 - 1])
        cm_q[(str(ds), str(bk))] = (q1, q0)

    pool_h11 = pool.merge(
        test_df[["lesion_uid", "stratum_key", "r_rho10_ak1", "p_mal11_ak1"]],
        on="lesion_uid",
        how="left",
    )
    assert pool_h11["r_rho10_ak1"].notna().all(), "Missing Head-11 scores for VLM-500!"
    abst_per_arch = np.zeros(len(pool_h11), dtype=bool)
    for i, r in enumerate(pool_h11.itertuples(index=False)):
        q1, q0 = cm_q.get((str(r.source_dataset), str(r.stratum_key)), (1.0, 1.0))
        s = float(r.r_rho10_ak1)
        in_m = (1.0 - s) <= q1
        in_b = s <= q0
        abst_per_arch[i] = (in_m == in_b)

    # Load ALL adjudicators (ZS encoders, ALL 6 P1 VLMs, ALL best P2/P4 VLMs, CoT-220, LoRA MG-4B fixedmod)
    c_df = pd.read_parquet(P2_DIR / "vlm500_natcomm_construct_bf16.parquet")
    cot_df = pd.read_parquet(P2_DIR / "vlm500_natcomm_cot500_bf16.parquet")
    zs_df = pd.read_parquet(P2_DIR / "vlm500_natcomm_zeroshot_encoders.parquet")

    adjudicators: dict[str, np.ndarray] = {
        "zs_dermlip_panderm": zs_df[zs_df["model_tag"] == "dermlip_panderm_zeroshot"].set_index("lesion_uid").loc[pool_uids, "p_zeroshot_mal"].to_numpy(float),
        "zs_dermfm_zero": zs_df[zs_df["model_tag"] == "dermfm_zero_zeroshot"].set_index("lesion_uid").loc[pool_uids, "p_zeroshot_mal"].to_numpy(float),
        "lora_mg4_448_fixedmod": lora_fm.loc[pool_uids, "p_mal"].to_numpy(float),
        "lora_mg4_orig448": lora_orig.loc[pool_uids, "p_P1_cal"].to_numpy(float),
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

    def _eval_abst_zone(mask: np.ndarray, zone_name: str) -> dict[str, Any]:
        enc_s = pool_h11["r_rho10_ak1"].to_numpy(float)
        ym = pool_y[mask]
        pm = pool_pids[mask]
        em = enc_s[mask]
        enc_auc = float(roc_auc_score(ym, em))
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
        for ak in adjudicators:
            adj_res[ak]["boot_holm_p_vs_enc"] = float(hp_st[ak])
            adj_res[ak]["boot_holm_p_blend_vs_enc"] = float(hp_bl[ak])
        return {
            "zone_name": zone_name,
            "n_abst": int(mask.sum()),
            "n_mal": int(ym.sum()),
            "encoder_auroc": enc_auc,
            "primary_p_test": "patient_cluster_bootstrap_holm",
            "adjudicators": adj_res,
        }

    # Also build shuffled 5-fold abstention zone for exact cross-reference
    enc_s_all = pool_h11["r_rho10_ak1"].to_numpy(float)
    sgkf5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    in1_5 = np.zeros(len(pool_y), dtype=bool)
    in0_5 = np.zeros(len(pool_y), dtype=bool)
    for ci, ti in sgkf5.split(np.zeros(len(pool_y)), pool_y, groups=pool_pids):
        sm = 1.0 - enc_s_all[ci][pool_y[ci] == 1]
        sb = enc_s_all[ci][pool_y[ci] == 0]
        k1 = math.ceil((len(sm) + 1) * 0.95)
        q1 = 1.0 if k1 > len(sm) else float(np.sort(sm)[k1 - 1])
        k0 = math.ceil((len(sb) + 1) * 0.85)
        q0 = 1.0 if k0 > len(sb) else float(np.sort(sb)[k0 - 1])
        in1_5[ti] = (1.0 - enc_s_all[ti]) <= q1
        in0_5[ti] = enc_s_all[ti] <= q0
    abst_5fold = (in1_5 & in0_5) | ((~in1_5) & (~in0_5))

    abst_per_archive_res = _eval_abst_zone(abst_per_arch, "strict_per_archive_mondrian_cluster_max")
    abst_5fold_res = _eval_abst_zone(abst_5fold, "pooled_vlm500_5fold_cv_reference")

    # ==========================================================================
    # 6/6 WRITE CLEAN, PURGED paper_stats_verified.json (ZERO STALE/LEGACY KEYS)
    # ==========================================================================
    print("6/6 Writing unified, purged paper_stats_verified.json...", flush=True)
    pstats = json.loads((PROC / "paper_stats_verified.json").read_text(encoding="utf-8"))

    # Purge ALL retired/stale keys cleanly
    for stale_k in ("backbones", "draft15_forensic_audits", "draft25_audits"):
        pstats.pop(stale_k, None)
    if "natcomm_phase2" in pstats:
        pstats["natcomm_phase2"].pop("nested120_gemini_clean_audit", None)
        pstats["natcomm_phase2"].pop("post_cutoff_2025_contamination_audit", None)

    pstats["final_freeze"] = {
        "schema_version": "final_freeze_v1",
        "primary_model": "head11",
        "primary_p_test": "patient_cluster_bootstrap_holm",
        "val_temp_split_n": 746,
        "oos_accounting": {
            "train_oos_retained": int(((mi["split"] == "train") & (mi["anatomical_domain"] == "OUT_OF_SCOPE_NAIL_MUCOSAL")).sum()),
            "val_oos_in_880": int(((mi["split"] == "val") & (mi["anatomical_domain"] == "OUT_OF_SCOPE_NAIL_MUCOSAL")).sum()),
            "val_total_early_stop": int((mi["split"] == "val").sum()),
            "val_clean_overlap_free": 746,
        },
        "five_arm_causal_ablation": causal_ablation,
        "suppl_table1a_head11_site_cal": h11_suppl_t1a_site_cal,
        "exact_dunn_100draw": {
            "binary_base": dunn_exact_bin,
            "head11_crc_rho10_w10": dunn_exact_crc,
        },
        "pillar2_head11_unified": {
            "provenance": "head11",
            "table2b_head11": wcp_h11_all["table2b_head11"],
            "suppl_table4a_lowdim_head11": wcp_h11_all["suppl_table4a_lowdim_head11"],
            "lscp_head11_recalibrated": lscp_h11_recal,
            "nexcp_head11": nexcp_h11,
            "lowshot_head11": lowshot_h11,
            "aci_and_stratified_dr_head11": aci_h11,
        },
        "vlm500_clean": {
            "lora_mg4_per_archive_intercept_shift": per_arch_intercept,
            "abstention_per_archive_mondrian": abst_per_archive_res,
            "abstention_5fold_reference": abst_5fold_res,
        },
    }
    (PROC / "paper_stats_verified.json").write_text(json.dumps(pstats, indent=2), encoding="utf-8")
    print("\n=== FINAL FREEZE UNIFIED PIPELINE COMPLETE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
