from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.core.schemas import (
    AnatomicalDomain,
    FSTStratum,
    Modality,
    build_conformal_stratum_key,
    derive_fst_stratum,
)


def _modality_onehot(modalities: Sequence[str]) -> np.ndarray:
    mp = {
        Modality.DERMOSCOPIC.value: [1.0, 0.0, 0.0],
        Modality.CLINICAL.value: [0.0, 1.0, 0.0],
        Modality.PAIRED.value: [0.0, 0.0, 1.0],
    }
    return np.asarray([mp[str(m)] for m in modalities], dtype=np.float64)


def weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    test_weight: float,
    alpha: float,
) -> float:
    """Exact Tibshirani et al. (NeurIPS 2019) finite-sample weighted conformal quantile.

    Computes Quantile_{1 - alpha}(sum_i p_i delta_{S_i} + p_inf delta_inf), where
    p_i = w_i / (sum_j w_j + w_test) and p_inf = w_test / (sum_j w_j + w_test).
    When all weights are equal, this reduces identically to Vovk S_(k), k = ceil((n+1)*(1-alpha)).
    """
    s_arr = np.asarray(scores, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    n = int(len(s_arr))
    if n == 0:
        return 1.0
    w_pos = np.maximum(w_arr, 0.0)
    wt = max(float(test_weight), 0.0)
    denom = float(np.sum(w_pos)) + wt
    if denom <= 0.0:
        return 1.0
    order = np.argsort(s_arr, kind="mergesort")
    s_sorted = s_arr[order]
    cum_p = np.cumsum(w_pos[order]) / denom
    target = 1.0 - float(alpha)
    idx = np.flatnonzero(cum_p >= target - 1e-12)
    if len(idx) == 0:
        return 1.0
    return float(min(max(s_sorted[int(idx[0])], 0.0), 1.0))


def estimate_covariate_weights(
    z_source: np.ndarray,
    mod_source: Sequence[str],
    z_target: np.ndarray,
    mod_target: Sequence[str],
    n_splits: int = 5,
    clip_percentiles: tuple[float, float] = (1.0, 99.0),
    c_reg: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate label-free covariate-shift importance weights w(x) = (n_src/n_tgt) * p/(1-p).

    Strictly unlabeled: uses only [z_joint, modality_onehot] — zero external labels or FST inputs.
    """
    zs = np.asarray(z_source, dtype=np.float64)
    zt = np.asarray(z_target, dtype=np.float64)
    xs = np.hstack([zs, _modality_onehot(mod_source)])
    xt = np.hstack([zt, _modality_onehot(mod_target)])
    n_src = len(xs)
    n_tgt = len(xt)
    x_all = np.vstack([xs, xt])
    y_dom = np.concatenate([np.zeros(n_src, dtype=np.int64), np.ones(n_tgt, dtype=np.int64)])

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_prob = np.zeros(len(x_all), dtype=np.float64)
    for tr_idx, va_idx in skf.split(x_all, y_dom):
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=c_reg, max_iter=500, random_state=seed)),
            ]
        )
        clf.fit(x_all[tr_idx], y_dom[tr_idx])
        oof_prob[va_idx] = clf.predict_proba(x_all[va_idx])[:, 1]

    dom_auroc = float(roc_auc_score(y_dom, oof_prob))
    eps = 1e-4
    p_clip = np.clip(oof_prob, eps, 1.0 - eps)
    raw_w = (n_src / max(1, n_tgt)) * (p_clip / (1.0 - p_clip))
    lo_val, hi_val = np.percentile(raw_w, list(clip_percentiles))
    w_clip = np.clip(raw_w, max(float(lo_val), eps), float(hi_val))
    w_src = w_clip[:n_src]
    w_tgt = w_clip[n_src:]

    sum_w = float(np.sum(w_src))
    sum_w2 = float(np.sum(w_src ** 2))
    ess = float((sum_w ** 2) / sum_w2) if sum_w2 > 0 else 0.0
    return {
        "w_source": w_src,
        "w_target": w_tgt,
        "ess_source": ess,
        "ess_ratio": float(ess / max(1, n_src)),
        "domain_clf_auroc": dom_auroc,
        "clip_low": float(lo_val),
        "clip_high": float(hi_val),
        "n_source": int(n_src),
        "n_target": int(n_tgt),
    }


def _summarize_binary_decisions(
    y: np.ndarray, referred: np.ndarray, abstained: np.ndarray
) -> dict[str, Any]:
    tp = int(np.sum((y == 1) & (referred == 1)))
    fn = int(np.sum((y == 1) & (referred == 0)))
    tn = int(np.sum((y == 0) & (referred == 0)))
    fp = int(np.sum((y == 0) & (referred == 1)))
    ab = int(np.sum(abstained == 1))
    n = int(len(y))
    return {
        "n": n,
        "n_mal": tp + fn,
        "n_ben": tn + fp,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "abstention_count": ab,
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else None,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "abstention_rate": float(ab / n) if n else None,
        "referral_burden": float((tp + fp) / n) if n else None,
    }


def evaluate_wcp_on_target(
    tier_a_cal_df: pd.DataFrame,
    target_df: pd.DataFrame,
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.15,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare unweighted zero-shot conformal vs label-free covariate-shift WCP (0 target labels)."""
    z_src = np.vstack([np.asarray(z, dtype=np.float64) for z in tier_a_cal_df["z_joint"]])
    z_tgt = np.vstack([np.asarray(z, dtype=np.float64) for z in target_df["z_joint"]])
    w_info = estimate_covariate_weights(
        z_source=z_src,
        mod_source=tier_a_cal_df["modality"].astype(str).tolist(),
        z_target=z_tgt,
        mod_target=target_df["modality"].astype(str).tolist(),
        n_splits=n_splits,
        seed=seed,
    )
    w_src = w_info["w_source"]
    w_tgt = w_info["w_target"]

    # Build modality-separated Tier-A source strata (fst_stratified_dermoscopy_enabled=False)
    def _stratum(row: Any) -> str:
        fst = derive_fst_stratum(int(row.fst_clinician) if pd.notna(row.fst_clinician) else None)
        return build_conformal_stratum_key(
            modality=Modality(str(row.modality)),
            anatomical_domain=AnatomicalDomain(str(row.anatomical_domain)),
            fst_stratum=fst,
            fst_stratified_dermoscopy_enabled=False,
        )

    src_keys = np.asarray([_stratum(r) for r in tier_a_cal_df.itertuples(index=False)])
    src_p = tier_a_cal_df["p_mal"].to_numpy(dtype=np.float64)
    src_y = tier_a_cal_df["malignancy_binary"].to_numpy(dtype=np.int64)

    # Also store pooled modality fallback within the same modality only if a clinical FST bucket is empty in Tier A
    src_mod = tier_a_cal_df["modality"].astype(str).to_numpy()
    src_dom = tier_a_cal_df["anatomical_domain"].astype(str).to_numpy()

    def _get_cal_indices(key: str, mod_str: str, dom_str: str) -> tuple[np.ndarray, bool]:
        idx = np.flatnonzero(src_keys == key)
        if len(idx) > 0:
            return idx, False
        idx_mod_dom = np.flatnonzero((src_mod == mod_str) & (src_dom == dom_str))
        if len(idx_mod_dom) > 0:
            return idx_mod_dom, True
        return np.flatnonzero(src_mod == mod_str), True

    # Evaluate both global-pooled WCP (single domain-weighted source) and modality-separated WCP
    tgt_y = target_df["malignancy_binary"].to_numpy(dtype=np.int64)
    tgt_p = target_df["p_mal"].to_numpy(dtype=np.float64)
    ref_wcp = np.zeros(len(target_df), dtype=np.int64)
    abst_wcp = np.zeros(len(target_df), dtype=np.int64)
    ref_uw = np.zeros(len(target_df), dtype=np.int64)
    abst_uw = np.zeros(len(target_df), dtype=np.int64)

    # Pre-compute stratum ESS diagnostics
    mal_idx_all = np.flatnonzero(src_y == 1)
    wm = w_src[mal_idx_all]
    ess_mal = float((np.sum(wm) ** 2) / np.sum(wm ** 2)) if np.sum(wm ** 2) > 0 else 0.0

    for i, row in enumerate(target_df.itertuples(index=False)):
        key = _stratum(row)
        cidx, _ = _get_cal_indices(key, str(row.modality), str(row.anatomical_domain))
        cy = src_y[cidx]
        cp = src_p[cidx]
        cw = w_src[cidx]
        c_mal = cidx[cy == 1]
        c_ben = cidx[cy == 0]
        ms = 1.0 - src_p[c_mal]
        bs = src_p[c_ben]
        mw = src_w = w_src[c_mal]
        bw = w_src[c_ben]

        # 1. Weighted conformal (Tibshirani et al. 2019)
        q1_w = weighted_conformal_quantile(ms, mw, float(w_tgt[i]), alpha_fn)
        q0_w = weighted_conformal_quantile(bs, bw, float(w_tgt[i]), alpha_fp)
        in_m_w = (1.0 - tgt_p[i]) <= q1_w
        in_b_w = tgt_p[i] <= q0_w
        ref_wcp[i] = 0 if (in_b_w and not in_m_w) else 1
        abst_wcp[i] = 1 if (in_b_w == in_m_w) else 0

        # 2. Unweighted zero-shot baseline (equal weights w=1)
        q1_u = weighted_conformal_quantile(ms, np.ones(len(ms)), 1.0, alpha_fn)
        q0_u = weighted_conformal_quantile(bs, np.ones(len(bs)), 1.0, alpha_fp)
        in_m_u = (1.0 - tgt_p[i]) <= q1_u
        in_b_u = tgt_p[i] <= q0_u
        ref_uw[i] = 0 if (in_b_u and not in_m_u) else 1
        abst_uw[i] = 1 if (in_b_u == in_m_u) else 0

    return {
        "n_target": int(len(target_df)),
        "domain_clf_auroc": w_info["domain_clf_auroc"],
        "ess_source_all": w_info["ess_source"],
        "ess_ratio_all": w_info["ess_ratio"],
        "ess_source_malignant": ess_mal,
        "ess_ratio_malignant": float(ess_mal / max(1, len(mal_idx_all))),
        "weight_clip_low": w_info["clip_low"],
        "weight_clip_high": w_info["clip_high"],
        "unweighted_zero_shot": _summarize_binary_decisions(tgt_y, ref_uw, abst_uw),
        "wcp_label_free": _summarize_binary_decisions(tgt_y, ref_wcp, abst_wcp),
    }


def run_online_aci_simulation(
    tier_a_cal_df: pd.DataFrame,
    target_df: pd.DataFrame,
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.15,
    gamma: float = 0.01,
    delay: int = 0,
    n_perms: int = 20,
    seed: int = 42,
    rolling_window: int = 50,
    n_traj_points: int = 12,
    feedback_mode: str = "oracle",
    audit_rate: float = 0.0,
    clip_lower: float = -1.0,
    clip_upper: float = 1.0,
) -> dict[str, Any]:
    """Simulate sequential clinic deployment with Online ACI (Gibbs & Candes, NeurIPS 2021).

    feedback_mode:
      - "oracle": unrealistic upper bound observing pathology on every arriving malignancy.
      - "naive_selective": pathology observed ONLY when referred == 1 (discharged FNs unobserved).
      - "ipw_audit": referred lesions observed + random fraction `audit_rate` of LOW_RISK_MONITOR
        discharges audited with unbiased Horvitz-Thompson (IPW) step on observed malignancies:
          if y==1 and referred==1: alpha_t += gamma * alpha_fn
          if y==1 and referred==0 and audited==1: alpha_t -= gamma * (1 - alpha_fn) / audit_rate
          if y==1 and referred==0 and audited==0: 0
        Wide default bounds [-1.0, 1.0] avoid lower-clipping bias on IPW downward jumps.
    """
    if feedback_mode not in ("oracle", "naive_selective", "ipw_audit"):
        raise ValueError(f"Unsupported feedback_mode={feedback_mode!r}")
    if feedback_mode == "ipw_audit" and not (0.0 < audit_rate <= 1.0):
        raise ValueError(f"ipw_audit requires 0 < audit_rate <= 1.0, got {audit_rate}")

    # Precompute sorted nonconformity scores per Tier-A stratum
    def _stratum(row: Any) -> str:
        fst = derive_fst_stratum(int(row.fst_clinician) if pd.notna(row.fst_clinician) else None)
        return build_conformal_stratum_key(
            modality=Modality(str(row.modality)),
            anatomical_domain=AnatomicalDomain(str(row.anatomical_domain)),
            fst_stratum=fst,
            fst_stratified_dermoscopy_enabled=False,
        )

    src_keys = np.asarray([_stratum(r) for r in tier_a_cal_df.itertuples(index=False)])
    src_mod = tier_a_cal_df["modality"].astype(str).to_numpy()
    src_dom = tier_a_cal_df["anatomical_domain"].astype(str).to_numpy()
    src_p = tier_a_cal_df["p_mal"].to_numpy(dtype=np.float64)
    src_y = tier_a_cal_df["malignancy_binary"].to_numpy(dtype=np.int64)

    cache_mal: dict[str, np.ndarray] = {}
    cache_qben: dict[str, float] = {}

    def _get_scores(key: str, mod_str: str, dom_str: str) -> tuple[np.ndarray, float]:
        ck = f"{key}|{mod_str}|{dom_str}"
        if ck not in cache_mal:
            idx = np.flatnonzero(src_keys == key)
            if len(idx) == 0:
                idx = np.flatnonzero((src_mod == mod_str) & (src_dom == dom_str))
            if len(idx) == 0:
                idx = np.flatnonzero(src_mod == mod_str)
            mal_s = np.sort(1.0 - src_p[idx[src_y[idx] == 1]])
            ben_s = np.sort(src_p[idx[src_y[idx] == 0]])
            q_ben = weighted_conformal_quantile(ben_s, np.ones(len(ben_s)), 1.0, alpha_fp)
            cache_mal[ck] = mal_s
            cache_qben[ck] = q_ben
        return cache_mal[ck], cache_qben[ck]

    def _q_from_sorted(arr: np.ndarray, a: float) -> float:
        n = len(arr)
        if a <= 0.0 or n == 0:
            return 1.0
        k = int(math.ceil((n + 1) * (1.0 - a)))
        if k > n:
            return 1.0
        return float(arr[max(k - 1, 0)])

    # Precompute target row arrays
    n_t = len(target_df)
    tgt_y = target_df["malignancy_binary"].to_numpy(dtype=np.int64)
    tgt_p = target_df["p_mal"].to_numpy(dtype=np.float64)
    tgt_mal_scores = []
    tgt_qben = np.zeros(n_t, dtype=np.float64)
    for i, r in enumerate(target_df.itertuples(index=False)):
        ms, qb = _get_scores(_stratum(r), str(r.modality), str(r.anatomical_domain))
        tgt_mal_scores.append(ms)
        tgt_qben[i] = qb

    pat_groups: dict[str, list[int]] = {}
    for pos, pid in enumerate(target_df["patient_uid"].astype(str).tolist()):
        pat_groups.setdefault(pid, []).append(pos)
    unique_pats = list(pat_groups.keys())

    rng = np.random.default_rng(seed)
    sens_list, spec_list, abst_list, ref_list, alpha_end_list = [], [], [], [], []
    eff_spec_list, eff_ref_list = [], []
    obs_ref_list, aud_dis_list = [], []
    roll_grid = np.linspace(0.0, 1.0, n_traj_points)
    traj_sens = np.zeros((n_perms, n_traj_points), dtype=np.float64)
    traj_alpha = np.zeros((n_perms, n_traj_points), dtype=np.float64)
    valid_traj_mask = np.zeros((n_perms, n_traj_points), dtype=bool)

    for p_idx in range(n_perms):
        perm_pats = list(unique_pats)
        rng.shuffle(perm_pats)
        order: list[int] = []
        for pid in perm_pats:
            order.extend(pat_groups[pid])

        alpha_t = float(alpha_fn)
        ref_seq = np.zeros(n_t, dtype=np.int64)
        abst_seq = np.zeros(n_t, dtype=np.int64)
        y_seq = np.zeros(n_t, dtype=np.int64)
        alpha_seq = np.zeros(n_t, dtype=np.float64)
        err_seq = np.zeros(n_t, dtype=np.float64)
        aud_seq = np.zeros(n_t, dtype=np.int64)

        for t, row_i in enumerate(order):
            fb_t = (t - 1) if delay == 0 else (t - 1 - delay)
            if fb_t >= 0 and y_seq[fb_t] == 1:
                if feedback_mode == "oracle":
                    alpha_t = float(np.clip(alpha_t + gamma * (alpha_fn - err_seq[fb_t]), clip_lower, clip_upper))
                elif feedback_mode == "naive_selective":
                    if ref_seq[fb_t] == 1:
                        # Unobserved discharged FNs leave only correct referrals (err=0)
                        alpha_t = float(np.clip(alpha_t + gamma * alpha_fn, clip_lower, clip_upper))
                elif feedback_mode == "ipw_audit":
                    if ref_seq[fb_t] == 1:
                        alpha_t = float(np.clip(alpha_t + gamma * alpha_fn, clip_lower, clip_upper))
                    elif aud_seq[fb_t] == 1:
                        step = -gamma * ((1.0 - alpha_fn) / audit_rate)
                        alpha_t = float(np.clip(alpha_t + step, clip_lower, clip_upper))

            alpha_seq[t] = alpha_t
            y_val = int(tgt_y[row_i])
            p_val = float(tgt_p[row_i])
            q1 = _q_from_sorted(tgt_mal_scores[row_i], alpha_t)
            q0 = float(tgt_qben[row_i])
            in_m = (1.0 - p_val) <= q1
            in_b = p_val <= q0
            referred = 0 if (in_b and not in_m) else 1
            abstained = 1 if (in_b == in_m) else 0
            audited = 1 if (feedback_mode == "ipw_audit" and referred == 0 and rng.random() < audit_rate) else 0
            y_seq[t] = y_val
            ref_seq[t] = referred
            abst_seq[t] = abstained
            aud_seq[t] = audited
            err_seq[t] = 1.0 if (y_val == 1 and referred == 0) else 0.0

        s = _summarize_binary_decisions(y_seq, ref_seq, abst_seq)
        n_ben = int(np.sum(y_seq == 0))
        tn_unaudited = int(np.sum((y_seq == 0) & (ref_seq == 0) & (aud_seq == 0)))
        n_referred = int(np.sum(ref_seq == 1))
        n_audited = int(np.sum(aud_seq == 1))
        sens_list.append(s["sensitivity"])
        spec_list.append(s["specificity"])
        eff_spec_list.append(float(tn_unaudited / n_ben) if n_ben else 0.0)
        eff_ref_list.append(float((n_referred + n_audited) / len(y_seq)) if len(y_seq) else 0.0)
        abst_list.append(s["abstention_rate"])
        ref_list.append(s["referral_burden"])
        alpha_end_list.append(alpha_t)
        obs_ref_list.append(float(n_referred))
        aud_dis_list.append(float(n_audited))

        # Rolling malignant sensitivity trajectory sampled on normalized clinic progress [0, 1]
        mal_positions = np.flatnonzero(y_seq == 1)
        for g_i, frac in enumerate(roll_grid):
            end_t = min(n_t, max(1, int(round(frac * n_t))))
            start_t = max(0, end_t - max(rolling_window, min(n_t, 50)))
            sub_y = y_seq[start_t:end_t]
            sub_r = ref_seq[start_t:end_t]
            if np.any(sub_y == 1):
                traj_sens[p_idx, g_i] = float(np.sum((sub_y == 1) & (sub_r == 1)) / np.sum(sub_y == 1))
                valid_traj_mask[p_idx, g_i] = True
            elif len(mal_positions) > 0:
                traj_sens[p_idx, g_i] = np.nan
            traj_alpha[p_idx, g_i] = float(alpha_seq[end_t - 1])

    def _ms(vals: list[float]) -> tuple[float, float]:
        a = np.asarray(vals, dtype=np.float64)
        return float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else 0.0

    traj_out = []
    for g_i, frac in enumerate(roll_grid):
        vm = valid_traj_mask[:, g_i]
        traj_out.append(
            {
                "progress_frac": float(frac),
                "approx_case_idx": int(round(frac * n_t)),
                "rolling_sens_mean": float(np.mean(traj_sens[vm, g_i])) if np.any(vm) else None,
                "rolling_sens_sd": float(np.std(traj_sens[vm, g_i], ddof=1)) if np.sum(vm) > 1 else 0.0,
                "alpha_t_mean": float(np.mean(traj_alpha[:, g_i])),
            }
        )

    return {
        "n_target": int(n_t),
        "feedback_mode": feedback_mode,
        "audit_rate": float(audit_rate),
        "clip_lower": float(clip_lower),
        "clip_upper": float(clip_upper),
        "gamma": float(gamma),
        "delay": int(delay),
        "n_perms": int(n_perms),
        "sensitivity_mean": _ms(sens_list)[0],
        "sensitivity_sd": _ms(sens_list)[1],
        "specificity_mean": _ms(spec_list)[0],
        "specificity_sd": _ms(spec_list)[1],
        "effective_specificity_mean": _ms(eff_spec_list)[0],
        "effective_specificity_sd": _ms(eff_spec_list)[1],
        "abstention_mean": _ms(abst_list)[0],
        "abstention_sd": _ms(abst_list)[1],
        "referral_mean": _ms(ref_list)[0],
        "referral_sd": _ms(ref_list)[1],
        "effective_referral_mean": _ms(eff_ref_list)[0],
        "effective_referral_sd": _ms(eff_ref_list)[1],
        "final_alpha_mean": _ms(alpha_end_list)[0],
        "final_alpha_sd": _ms(alpha_end_list)[1],
        "n_referred_observed_mean": _ms(obs_ref_list)[0],
        "n_discharges_audited_mean": _ms(aud_dis_list)[0],
        "rolling_trajectory": traj_out,
    }
