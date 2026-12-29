from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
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
    groups_source: Sequence[str] | None = None,
    groups_target: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Estimate label-free covariate-shift importance weights w(x) = (n_src/n_tgt) * p/(1-p).

    Strictly unlabeled: uses only [z_joint, modality_onehot] — zero external labels or FST inputs.
    Uses patient-grouped StratifiedGroupKFold when patient IDs are supplied to eliminate
    multi-lesion patient leakage across domain-classifier folds.
    """
    zs = np.asarray(z_source, dtype=np.float64)
    zt = np.asarray(z_target, dtype=np.float64)
    xs = np.hstack([zs, _modality_onehot(mod_source)])
    xt = np.hstack([zt, _modality_onehot(mod_target)])
    n_src = len(xs)
    n_tgt = len(xt)
    x_all = np.vstack([xs, xt])
    y_dom = np.concatenate([np.zeros(n_src, dtype=np.int64), np.ones(n_tgt, dtype=np.int64)])

    if groups_source is not None and groups_target is not None:
        g_all = np.asarray(
            [f"src::{g}" for g in groups_source] + [f"tgt::{g}" for g in groups_target]
        )
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(x_all, y_dom, g_all)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(x_all, y_dom)

    oof_prob = np.zeros(len(x_all), dtype=np.float64)
    for tr_idx, va_idx in split_iter:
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
    p_inf = w_tgt / (sum_w + w_tgt) if sum_w > 0 else np.ones(n_tgt, dtype=np.float64)
    return {
        "w_source": w_src,
        "w_target": w_tgt,
        "ess_source": ess,
        "ess_ratio": float(ess / max(1, n_src)),
        "median_p_inf": float(np.median(p_inf)),
        "p90_p_inf": float(np.percentile(p_inf, 90)),
        "domain_clf_auroc": dom_auroc,
        "clip_low": float(lo_val),
        "clip_high": float(hi_val),
        "n_source": int(n_src),
        "n_target": int(n_tgt),
        "patient_grouped_cv": bool(groups_source is not None and groups_target is not None),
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
    c_reg: float = 0.5,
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
        c_reg=c_reg,
        seed=seed,
        groups_source=tier_a_cal_df["patient_uid"].astype(str).tolist() if "patient_uid" in tier_a_cal_df.columns else None,
        groups_target=target_df["patient_uid"].astype(str).tolist() if "patient_uid" in target_df.columns else None,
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
    p_inf_stratum_mal = np.zeros(len(target_df), dtype=np.float64)
    q1_wcp_clamped = np.zeros(len(target_df), dtype=np.int64)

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

        # Exact stratum-malignant Tibshirani infinite-mass weight dictating q_1 = 1.0 clamping
        sum_mw = float(np.sum(mw))
        p_inf_stratum_mal[i] = float(w_tgt[i] / (sum_mw + w_tgt[i])) if sum_mw > 0.0 else 1.0

        # 1. Weighted conformal (Tibshirani et al. 2019)
        q1_w = weighted_conformal_quantile(ms, mw, float(w_tgt[i]), alpha_fn)
        q0_w = weighted_conformal_quantile(bs, bw, float(w_tgt[i]), alpha_fp)
        if q1_w >= 1.0 - 1e-12:
            q1_wcp_clamped[i] = 1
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
        "median_p_inf": w_info["median_p_inf"],
        "p90_p_inf": w_info["p90_p_inf"],
        "median_p_inf_stratum_mal": float(np.median(p_inf_stratum_mal)) if len(p_inf_stratum_mal) else 1.0,
        "p90_p_inf_stratum_mal": float(np.percentile(p_inf_stratum_mal, 90.0)) if len(p_inf_stratum_mal) else 1.0,
        "wcp_q1_clamped_frac": float(np.mean(q1_wcp_clamped)) if len(q1_wcp_clamped) else 0.0,
        "patient_grouped_cv": w_info["patient_grouped_cv"],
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
    alpha0: float | None = None,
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
    max_freeze_list: list[float] = []
    alpha_freeze_frac_list: list[float] = []
    q1_max_freeze_list: list[float] = []
    q1_freeze_frac_list: list[float] = []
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

        alpha_t = float(alpha_fn if alpha0 is None else alpha0)
        ref_seq = np.zeros(n_t, dtype=np.int64)
        abst_seq = np.zeros(n_t, dtype=np.int64)
        y_seq = np.zeros(n_t, dtype=np.int64)
        alpha_seq = np.zeros(n_t, dtype=np.float64)
        err_seq = np.zeros(n_t, dtype=np.float64)
        aud_seq = np.zeros(n_t, dtype=np.int64)
        cur_freeze = 0
        max_freeze = 0
        alpha_freeze_steps = 0
        cur_q1_freeze = 0
        max_q1_freeze = 0
        q1_freeze_steps = 0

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
            if alpha_t <= 0.0:
                cur_freeze += 1
                alpha_freeze_steps += 1
                if cur_freeze > max_freeze:
                    max_freeze = cur_freeze
            else:
                cur_freeze = 0
            y_val = int(tgt_y[row_i])
            p_val = float(tgt_p[row_i])
            q1 = _q_from_sorted(tgt_mal_scores[row_i], alpha_t)
            if q1 >= 1.0 - 1e-12:
                cur_q1_freeze += 1
                q1_freeze_steps += 1
                if cur_q1_freeze > max_q1_freeze:
                    max_q1_freeze = cur_q1_freeze
            else:
                cur_q1_freeze = 0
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
        max_freeze_list.append(float(max_freeze))
        alpha_freeze_frac_list.append(float(alpha_freeze_steps / max(1, n_t)))
        q1_max_freeze_list.append(float(max_q1_freeze))
        q1_freeze_frac_list.append(float(q1_freeze_steps / max(1, n_t)))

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
        "max_consecutive_freeze_mean": _ms(max_freeze_list)[0],
        "max_consecutive_freeze_sd": _ms(max_freeze_list)[1],
        "alpha_freeze_frac_mean": _ms(alpha_freeze_frac_list)[0],
        "q1_max_consecutive_freeze_mean": _ms(q1_max_freeze_list)[0],
        "q1_max_consecutive_freeze_sd": _ms(q1_max_freeze_list)[1],
        "q1_freeze_frac_mean": _ms(q1_freeze_frac_list)[0],
        "rolling_trajectory": traj_out,
    }


def _precompute_tier_a_score_cache(
    tier_a_cal_df: pd.DataFrame, alpha_fp: float
) -> tuple[Any, dict[str, np.ndarray], dict[str, float]]:
    """Precompute sorted Tier-A nonconformity scores and benign quantiles per stratum."""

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

    def _get(key: str, mod_str: str, dom_str: str) -> tuple[np.ndarray, float]:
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

    return (_stratum, _get), cache_mal, cache_qben


def _q_from_sorted_scores(arr: np.ndarray, a: float) -> float:
    n = len(arr)
    if a <= 0.0 or n == 0:
        return 1.0
    k = int(math.ceil((n + 1) * (1.0 - a)))
    if k > n:
        return 1.0
    return float(arr[max(k - 1, 0)])


def run_dr_aci_simulation(
    tier_a_cal_df: pd.DataFrame,
    target_df: pd.DataFrame,
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.15,
    alpha0: float = 0.01,
    gamma: float = 0.01,
    audit_rate: float = 0.10,
    delay: int = 10,
    n_perms: int = 20,
    seed: int = 42,
    clip_lower: float = -1.0,
    clip_upper: float = 1.0,
    variance_scale_step: bool = True,
    use_online_target_bank: bool = True,
    require_non_degenerate_bank: bool = True,
    stratify_bank: bool = True,
    stratify_alpha: bool = True,
    min_target_mal_for_bank: int = 20,
    rolling_window: int = 50,
    n_traj_points: int = 12,
) -> dict[str, Any]:
    """Variance-stabilized Doubly-Robust (AIPW) Online ACI with IPW-weighted target reservoir.

    At delayed feedback step `fb_t = t - 1 - delay`:
      - Referred lesion (`ref == 1`): pathology observed deterministically.
        If `y == 1`: `delta = +alpha_fn`, else `0`.
      - Discharged lesion (`ref == 0`): pathology observed with probability `audit_rate` (`A_t`).
        Unbiased AIPW estimator using the classifier's predicted risk `p_hat` as control variate:
          `delta = -(1 - alpha_fn) * [p_hat + (A_t / audit_rate) * (y - p_hat)]`
        Exact conditional expectation given `(X, y, ref=0)` is `-y * (1 - alpha_fn)`,
        regardless of miscalibration of `p_hat`.
      - Step size: `gamma_eff = gamma * sqrt(audit_rate)` when `variance_scale_step=True`.
      - Optional heuristic IPW-weighted target reservoir (`use_online_target_bank=True`):
        Once `>= min_target_mal_for_bank` resolved target malignancies accumulate (weight `1.0`
        if referred, `1.0 / audit_rate` if audited discharge), `q_1` is updated via a heuristic
        online IPW-reweighted empirical quantile on the pooled target bank (keeping `q_0` fixed
        on Tier A). Because inclusion is adaptive and score-dependent, this does not carry
        Tibshirani et al.'s static finite-sample weighted-exchangeability guarantee.
    """
    if not (0.0 < audit_rate <= 1.0):
        raise ValueError(f"run_dr_aci_simulation requires 0 < audit_rate <= 1.0, got {audit_rate}")

    (_stratum, _get_scores), _, _ = _precompute_tier_a_score_cache(tier_a_cal_df, alpha_fp)

    n_t = len(target_df)
    tgt_y = target_df["malignancy_binary"].to_numpy(dtype=np.int64)
    tgt_p = np.clip(target_df["p_mal"].to_numpy(dtype=np.float64), 0.0, 1.0)
    tgt_mal_scores: list[np.ndarray] = []
    tgt_strata: list[str] = []
    tgt_alpha_strata: list[str] = []
    tgt_qben = np.zeros(n_t, dtype=np.float64)
    for i, r in enumerate(target_df.itertuples(index=False)):
        bk = _stratum(r)
        ms, qb = _get_scores(bk, str(r.modality), str(r.anatomical_domain))
        tgt_mal_scores.append(ms)
        tgt_strata.append(bk if stratify_bank else "__GLOBAL__")
        tgt_alpha_strata.append(bk if stratify_alpha else "__GLOBAL__")
        tgt_qben[i] = qb

    pat_groups: dict[str, list[int]] = {}
    for pos, pid in enumerate(target_df["patient_uid"].astype(str).tolist()):
        pat_groups.setdefault(pid, []).append(pos)
    unique_pats = list(pat_groups.keys())

    gamma_eff = float(gamma * math.sqrt(audit_rate)) if variance_scale_step else float(gamma)
    rng = np.random.default_rng(seed)

    sens_list, spec_list, abst_list, ref_list, alpha_end_list = [], [], [], [], []
    eff_spec_list, eff_ref_list = [], []
    obs_ref_list, aud_dis_list = [], []
    max_freeze_list: list[float] = []
    freeze_frac_list: list[float] = []
    q1_max_freeze_list: list[float] = []
    q1_freeze_frac_list: list[float] = []
    bank_used_frac_list: list[float] = []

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

        alpha_by_b: dict[str, float] = {}
        ref_seq = np.zeros(n_t, dtype=np.int64)
        abst_seq = np.zeros(n_t, dtype=np.int64)
        y_seq = np.zeros(n_t, dtype=np.int64)
        p_seq = np.zeros(n_t, dtype=np.float64)
        alpha_seq = np.zeros(n_t, dtype=np.float64)
        aud_seq = np.zeros(n_t, dtype=np.int64)

        bank_scores_by_b: dict[str, list[float]] = {}
        bank_weights_by_b: dict[str, list[float]] = {}
        bank_q1_cache: dict[str, tuple[float, float]] = {}
        bank_steps = 0
        cur_freeze = 0
        max_freeze = 0
        freeze_steps = 0
        cur_q1_freeze = 0
        max_q1_freeze = 0
        q1_freeze_steps = 0

        for t, row_i in enumerate(order):
            fb_t = (t - 1) if delay == 0 else (t - 1 - delay)
            if fb_t >= 0:
                y_fb = int(y_seq[fb_t])
                r_fb = int(ref_seq[fb_t])
                a_fb = int(aud_seq[fb_t])
                p_fb = float(p_seq[fb_t])
                bk_fb = tgt_strata[order[fb_t]]
                bk_alpha_fb = tgt_alpha_strata[order[fb_t]]
                delta = 0.0
                if r_fb == 1:
                    if y_fb == 1:
                        delta = float(alpha_fn)
                        bank_scores_by_b.setdefault(bk_fb, []).append(1.0 - p_fb)
                        bank_weights_by_b.setdefault(bk_fb, []).append(1.0)
                        bank_q1_cache.pop(bk_fb, None)
                else:
                    aipw_y = p_fb + (float(a_fb) / float(audit_rate)) * (float(y_fb) - p_fb)
                    delta = -(1.0 - float(alpha_fn)) * aipw_y
                    if a_fb == 1 and y_fb == 1:
                        bank_scores_by_b.setdefault(bk_fb, []).append(1.0 - p_fb)
                        bank_weights_by_b.setdefault(bk_fb, []).append(1.0 / float(audit_rate))
                        bank_q1_cache.pop(bk_fb, None)
                if delta != 0.0:
                    prev_a = alpha_by_b.get(bk_alpha_fb, float(alpha0))
                    alpha_by_b[bk_alpha_fb] = float(
                        np.clip(prev_a + gamma_eff * delta, clip_lower, clip_upper)
                    )
                    if stratify_alpha and stratify_bank:
                        bank_q1_cache.pop(bk_fb, None)
                    else:
                        bank_q1_cache.clear()

            bk_cur = tgt_strata[row_i]
            bk_alpha_cur = tgt_alpha_strata[row_i]
            alpha_cur = alpha_by_b.get(bk_alpha_cur, float(alpha0))
            alpha_seq[t] = alpha_cur
            if alpha_cur <= 0.0:
                cur_freeze += 1
                freeze_steps += 1
                if cur_freeze > max_freeze:
                    max_freeze = cur_freeze
            else:
                cur_freeze = 0

            y_val = int(tgt_y[row_i])
            p_val = float(tgt_p[row_i])
            cur_scores = bank_scores_by_b.get(bk_cur, [])
            cur_weights = bank_weights_by_b.get(bk_cur, [])
            bank_has_count = use_online_target_bank and len(cur_scores) >= min_target_mal_for_bank
            if require_non_degenerate_bank:
                # Zero-parameter Vovk / Tibshirani non-degeneracy guard per Mondrian stratum:
                # weighted quantile avoids guaranteed q_1=1.0 clamping iff p_inf = 1/(sum(w)+1) <= alpha_{t,g}
                # <=> sum(w) >= (1 - alpha_{t,g}) / alpha_{t,g}.
                bank_ready = (
                    bank_has_count
                    and (alpha_cur > 0.0)
                    and (float(sum(cur_weights)) >= (1.0 - alpha_cur) / alpha_cur)
                )
            else:
                bank_ready = bank_has_count

            if bank_ready:
                bank_steps += 1
                if alpha_cur <= 0.0:
                    q1 = 1.0
                elif bk_cur in bank_q1_cache and bank_q1_cache[bk_cur][0] == alpha_cur:
                    q1 = bank_q1_cache[bk_cur][1]
                else:
                    q1 = weighted_conformal_quantile(
                        np.asarray(cur_scores, dtype=np.float64),
                        np.asarray(cur_weights, dtype=np.float64),
                        1.0,
                        alpha_cur,
                    )
                    bank_q1_cache[bk_cur] = (alpha_cur, q1)
            else:
                q1 = _q_from_sorted_scores(tgt_mal_scores[row_i], alpha_cur)

            if q1 >= 1.0 - 1e-12:
                cur_q1_freeze += 1
                q1_freeze_steps += 1
                if cur_q1_freeze > max_q1_freeze:
                    max_q1_freeze = cur_q1_freeze
            else:
                cur_q1_freeze = 0

            q0 = float(tgt_qben[row_i])
            in_m = (1.0 - p_val) <= q1
            in_b = p_val <= q0
            referred = 0 if (in_b and not in_m) else 1
            abstained = 1 if (in_b == in_m) else 0
            audited = 1 if (referred == 0 and rng.random() < audit_rate) else 0
            y_seq[t] = y_val
            p_seq[t] = p_val
            ref_seq[t] = referred
            abst_seq[t] = abstained
            aud_seq[t] = audited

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
        alpha_end_list.append(
            float(np.mean(list(alpha_by_b.values()))) if alpha_by_b else float(alpha0)
        )
        obs_ref_list.append(float(n_referred))
        aud_dis_list.append(float(n_audited))
        max_freeze_list.append(float(max_freeze))
        freeze_frac_list.append(float(freeze_steps / max(1, n_t)))
        q1_max_freeze_list.append(float(max_q1_freeze))
        q1_freeze_frac_list.append(float(q1_freeze_steps / max(1, n_t)))
        bank_used_frac_list.append(float(bank_steps / max(1, n_t)))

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
        "controller": "DR_ACI_BANK" if use_online_target_bank else "DR_ACI_NO_BANK",
        "alpha_fn": float(alpha_fn),
        "alpha_fp": float(alpha_fp),
        "alpha0": float(alpha0),
        "gamma": float(gamma),
        "gamma_eff": float(gamma_eff),
        "variance_scale_step": bool(variance_scale_step),
        "use_online_target_bank": bool(use_online_target_bank),
        "require_non_degenerate_bank": bool(require_non_degenerate_bank),
        "stratify_bank": bool(stratify_bank),
        "stratify_alpha": bool(stratify_alpha),
        "min_target_mal_for_bank": int(min_target_mal_for_bank),
        "audit_rate": float(audit_rate),
        "clip_lower": float(clip_lower),
        "clip_upper": float(clip_upper),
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
        "max_consecutive_freeze_mean": _ms(max_freeze_list)[0],
        "max_consecutive_freeze_sd": _ms(max_freeze_list)[1],
        "alpha_freeze_frac_mean": _ms(freeze_frac_list)[0],
        "freeze_frac_mean": _ms(freeze_frac_list)[0],
        "q1_max_consecutive_freeze_mean": _ms(q1_max_freeze_list)[0],
        "q1_max_consecutive_freeze_sd": _ms(q1_max_freeze_list)[1],
        "q1_freeze_frac_mean": _ms(q1_freeze_frac_list)[0],
        "target_bank_active_frac_mean": _ms(bank_used_frac_list)[0],
        "rolling_trajectory": traj_out,
    }


def run_ess_gated_shift_controller(
    tier_a_cal_df: pd.DataFrame,
    target_df: pd.DataFrame,
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.15,
    ess_ratio_threshold: float = 0.10,
    ess_count_threshold: float = 100.0,
    wcp_max_abstention_threshold: float = 0.85,
    alpha0: float = 0.01,
    gamma: float = 0.01,
    audit_rate: float = 0.10,
    delay: int = 10,
    n_perms: int = 20,
    n_splits: int = 5,
    seed: int = 42,
    wcp_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A priori unlabeled ESS-Gated WCP + Variance-Stabilized DR-ACI+Bank router (EG-DR-ACI).

    Routing rule (uses ZERO target labels):
      If `ess_ratio_all >= ess_ratio_threshold`
    Primary parameter-free Tibshirani et al. (2019) infinite-mass gate:
      If `median_p_inf <= alpha_fn` (avoiding guaranteed q_1 = 1.0 clamping):
           route to `WCP_ZERO_LABEL` (0 target labels, 0 discharge audits).
      Else:
           route to `DR_ACI_BANK` (AIPW online control + IPW-weighted global target reservoir).
      (Legacy ESS thresholds are kept only as unused fallback if `median_p_inf` is absent.)
    """
    w_res = (
        wcp_result
        if wcp_result is not None
        else evaluate_wcp_on_target(
            tier_a_cal_df, target_df, alpha_fn=alpha_fn, alpha_fp=alpha_fp, n_splits=n_splits, seed=seed
        )
    )
    ess_ratio = float(w_res["ess_ratio_all"])
    ess_count = float(w_res["ess_source_all"])
    wcp_abst = float(w_res["wcp_label_free"]["abstention_rate"])
    median_p_inf = w_res.get("median_p_inf")
    if median_p_inf is not None:
        # Parameter-free theoretical Tibshirani et al. (2019) infinite-mass condition:
        # WCP avoids guaranteed q_1 = 1.0 clamping only when p_inf = w_test / (sum w_src + w_test) <= alpha_fn.
        pass_gate = float(median_p_inf) <= float(alpha_fn)
        gate_mode = "tibshirani_p_inf_le_alpha_fn"
    else:
        pass_gate = (
            ess_ratio >= ess_ratio_threshold
            and ess_count >= ess_count_threshold
            and wcp_abst <= wcp_max_abstention_threshold
        )
        gate_mode = "legacy_ess_fallback"
    routed = "WCP_ZERO_LABEL" if pass_gate else "DR_ACI_BANK"

    if pass_gate:
        wc = w_res["wcp_label_free"]
        wcp_clamped_frac = float(w_res.get("wcp_q1_clamped_frac", 0.0))
        return {
            "n_target": int(len(target_df)),
            "routed_method": routed,
            "gate_passed": True,
            "gate_mode": gate_mode,
            "gate_thresholds": {
                "p_inf_threshold_alpha_fn": float(alpha_fn),
                "ess_ratio_threshold": float(ess_ratio_threshold),
                "ess_count_threshold": float(ess_count_threshold),
                "wcp_max_abstention_threshold": float(wcp_max_abstention_threshold),
            },
            "gate_diagnostics": {
                "median_p_inf": float(median_p_inf) if median_p_inf is not None else None,
                "median_p_inf_stratum_mal": w_res.get("median_p_inf_stratum_mal"),
                "wcp_q1_clamped_frac": wcp_clamped_frac,
                "ess_ratio_all": ess_ratio,
                "ess_source_all": ess_count,
                "unlabeled_wcp_abstention": wcp_abst,
                "domain_clf_auroc": float(w_res["domain_clf_auroc"]),
            },
            "audit_rate_configured": float(audit_rate),
            "sensitivity_mean": float(wc["sensitivity"]),
            "sensitivity_sd": 0.0,
            "specificity_mean": float(wc["specificity"]),
            "specificity_sd": 0.0,
            "effective_specificity_mean": float(wc["specificity"]),
            "effective_specificity_sd": 0.0,
            "abstention_mean": float(wc["abstention_rate"]),
            "abstention_sd": 0.0,
            "referral_mean": float(wc["referral_burden"]),
            "referral_sd": 0.0,
            "effective_referral_mean": float(wc["referral_burden"]),
            "effective_referral_sd": 0.0,
            "n_discharges_audited_mean": 0.0,
            "max_consecutive_freeze_mean": 0.0,
            "max_consecutive_freeze_sd": 0.0,
            "freeze_frac_mean": 0.0,
            "q1_max_consecutive_freeze_mean": 0.0,
            "q1_max_consecutive_freeze_sd": 0.0,
            "q1_freeze_frac_mean": wcp_clamped_frac,
            "details": w_res,
        }

    dr_res = run_dr_aci_simulation(
        tier_a_cal_df=tier_a_cal_df,
        target_df=target_df,
        alpha_fn=alpha_fn,
        alpha_fp=alpha_fp,
        alpha0=alpha0,
        gamma=gamma,
        audit_rate=audit_rate,
        delay=delay,
        n_perms=n_perms,
        seed=seed,
        clip_lower=-1.0,
        clip_upper=1.0,
        variance_scale_step=True,
        use_online_target_bank=True,
        require_non_degenerate_bank=True,
        min_target_mal_for_bank=20,
    )
    return {
        "n_target": int(len(target_df)),
        "routed_method": routed,
        "gate_passed": False,
        "gate_mode": gate_mode,
        "gate_thresholds": {
            "p_inf_threshold_alpha_fn": float(alpha_fn),
            "ess_ratio_threshold": float(ess_ratio_threshold),
            "ess_count_threshold": float(ess_count_threshold),
            "wcp_max_abstention_threshold": float(wcp_max_abstention_threshold),
        },
        "gate_diagnostics": {
            "median_p_inf": float(median_p_inf) if median_p_inf is not None else None,
            "ess_ratio_all": ess_ratio,
            "ess_source_all": ess_count,
            "unlabeled_wcp_abstention": wcp_abst,
            "domain_clf_auroc": float(w_res["domain_clf_auroc"]),
        },
        "audit_rate_configured": float(audit_rate),
        "sensitivity_mean": dr_res["sensitivity_mean"],
        "sensitivity_sd": dr_res["sensitivity_sd"],
        "specificity_mean": dr_res["specificity_mean"],
        "specificity_sd": dr_res["specificity_sd"],
        "effective_specificity_mean": dr_res["effective_specificity_mean"],
        "effective_specificity_sd": dr_res["effective_specificity_sd"],
        "abstention_mean": dr_res["abstention_mean"],
        "abstention_sd": dr_res["abstention_sd"],
        "referral_mean": dr_res["referral_mean"],
        "referral_sd": dr_res["referral_sd"],
        "effective_referral_mean": dr_res["effective_referral_mean"],
        "effective_referral_sd": dr_res["effective_referral_sd"],
        "n_discharges_audited_mean": dr_res["n_discharges_audited_mean"],
        "max_consecutive_freeze_mean": dr_res["max_consecutive_freeze_mean"],
        "max_consecutive_freeze_sd": dr_res["max_consecutive_freeze_sd"],
        "freeze_frac_mean": dr_res["freeze_frac_mean"],
        "q1_max_consecutive_freeze_mean": dr_res["q1_max_consecutive_freeze_mean"],
        "q1_max_consecutive_freeze_sd": dr_res["q1_max_consecutive_freeze_sd"],
        "q1_freeze_frac_mean": dr_res["q1_freeze_frac_mean"],
        "details": dr_res,
    }
