from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax
from scipy.stats import beta as beta_dist
from sklearn.metrics import average_precision_score, roc_auc_score

from backend.core.schemas import (
    AnatomicalDomain,
    DX11Class,
    MALIGNANT_11_CLASSES,
    Modality,
    build_conformal_stratum_key,
)
from backend.models.dual_stream import DX11_ORDER, MALIGNANT_11_INDICES
from backend.services.conformal_referral import MondrianConformalCalibrator
from backend.services.shift_conformal import (
    evaluate_wcp_on_target,
    run_dr_aci_simulation,
    run_online_aci_simulation,
    weighted_conformal_quantile,
)
from scripts.compute_v2_option_a_stats import (
    _cal_metrics,
    _cluster_boot_ci,
    _cluster_boot_p,
    _delong_two_sample_p,
    _fst_list,
    _holm_adjust,
    _vovk_q,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
WEIGHTS = ROOT / "data" / "weights"
OUT_JSON = PROCESSED / "natcomm_phase1_stats.json"
OUT_PARQUET = PROCESSED / "predictions_head11_all.parquet"

MEL_IDX = DX11_ORDER.index(DX11Class.MEL)
AKIEC_IDX = DX11_ORDER.index(DX11Class.AKIEC)
MAL_AK1_IDXS = list(MALIGNANT_11_INDICES)  # bcc, sccka, mel, akiec, mal_oth
MAL_AK0_IDXS = [i for i in MAL_AK1_IDXS if i != AKIEC_IDX]  # bcc, sccka, mel, mal_oth
K_AK1_IDXS = [i for i in MAL_AK1_IDXS if i != MEL_IDX]
K_AK0_IDXS = [i for i in MAL_AK0_IDXS if i != MEL_IDX]

TIER_A_DS = ("milk10k", "bald", "derm7pt", "pad_ufes_20")
TIER_B_DS = ("mra_midas", "ddi", "ddi2")
ALL_DS = TIER_A_DS + TIER_B_DS


def _extract_head11_all() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract frozen head_11class & head_mal logits across all 11,320 clean lesions (zero retraining)."""
    base_df = pd.read_parquet(PROCESSED / "predictions_equal_logit_m749.parquet").copy()
    uid_order = base_df["lesion_uid"].astype(str).tolist()
    n = len(uid_order)

    z11_by_bk: dict[str, np.ndarray] = {}
    zmal_by_bk: dict[str, np.ndarray] = {}
    repro_max_err: dict[str, float] = {}

    for bk in ("dermfm_zero", "dermlip_panderm", "dinov2_vitb14"):
        pdf = pd.read_parquet(PROCESSED / f"predictions_{bk}.parquet").set_index("lesion_uid").loc[uid_order]
        z_joint = np.vstack(pdf["z_joint"].to_list()).astype(np.float32)
        ckpt = torch.load(WEIGHTS / f"v2_{bk}.pt", map_location="cpu", weights_only=False)
        sd = ckpt["fusion_state_dict"]
        w11 = sd["head_11class.weight"].float().numpy()
        b11 = sd["head_11class.bias"].float().numpy()
        wm = sd["head_mal.weight"].float().numpy()
        bm = sd["head_mal.bias"].float().numpy()
        t0 = float(ckpt["temperature"])

        logits_11 = z_joint @ w11.T + b11[None, :]
        logits_mal = z_joint @ wm.T + bm[None, :]
        p_check = softmax(logits_mal / t0, axis=-1)[:, 1]
        repro_max_err[bk] = float(np.max(np.abs(p_check - pdf["p_mal"].to_numpy(float))))

        z11_by_bk[bk] = logits_11.astype(np.float64)
        zmal_by_bk[bk] = (logits_mal[:, 1] - logits_mal[:, 0]).astype(np.float64)

    z11_eq = (z11_by_bk["dermfm_zero"] + z11_by_bk["dermlip_panderm"] + z11_by_bk["dinov2_vitb14"]) / 3.0
    zmal_eq = (zmal_by_bk["dermfm_zero"] + zmal_by_bk["dermlip_panderm"] + zmal_by_bk["dinov2_vitb14"]) / 3.0

    # Overlap-free biopsy-proven internal validation mask (746 overlap-free + 749 full check)
    stats_prev = json.loads((PROCESSED / "paper_stats_verified.json").read_text(encoding="utf-8"))
    val_overlap_uids = {"milk10k::IL_6511492", "milk10k::IL_9184351", "milk10k::IL_9554628"}
    ov_json = PROCESSED / "dermfm_pretraining_overlaps.json"
    if ov_json.exists():
        val_overlap_uids |= set(json.loads(ov_json.read_text(encoding="utf-8")).get("flagged_eval_lesion_uids", []))

    val_mask_749 = (
        (base_df["split"] == "val")
        & (base_df["biopsy_proven"] == True)  # noqa: E712
        & (base_df["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")
    )
    val_mask_746 = val_mask_749 & (~base_df["lesion_uid"].astype(str).isin(val_overlap_uids))

    dx_to_idx = {c.value: i for i, c in enumerate(DX11_ORDER)}
    y11_all = base_df["dx_11class"].map(dx_to_idx).fillna(-1).astype(int).to_numpy()
    val_11_mask = val_mask_746.to_numpy() & (y11_all >= 0)
    val_11_mask_749 = val_mask_749.to_numpy() & (y11_all >= 0)

    def _fit_t11(logits: np.ndarray, mask: np.ndarray) -> float:
        L = logits[mask]
        Y = y11_all[mask]

        def _nll(T: float) -> float:
            p = softmax(L / T, axis=-1)
            return float(-np.mean(np.log(np.clip(p[np.arange(len(Y)), Y], 1e-12, 1.0))))

        return float(minimize_scalar(_nll, bounds=(0.1, 5.0), method="bounded").x)

    t11_746 = _fit_t11(z11_eq, val_11_mask)
    t11_749 = _fit_t11(z11_eq, val_11_mask_749)
    t11_by_bk = {bk: _fit_t11(z11_by_bk[bk], val_11_mask) for bk in z11_by_bk}

    p11_eq = softmax(z11_eq / t11_746, axis=-1)
    p_mel = p11_eq[:, MEL_IDX]
    p_k_ak1 = p11_eq[:, K_AK1_IDXS].sum(axis=-1)
    p_k_ak0 = p11_eq[:, K_AK0_IDXS].sum(axis=-1)
    p_b_ak1 = np.clip(1.0 - p_mel - p_k_ak1, 1e-12, 1.0)
    p_b_ak0 = np.clip(1.0 - p_mel - p_k_ak0, 1e-12, 1.0)

    out_df = base_df.copy()
    out_df["l_mel_eq"] = z11_eq[:, MEL_IDX]
    out_df["p_mel_eq"] = p_mel
    out_df["p_mal11_ak1"] = p_mel + p_k_ak1
    out_df["p_mal11_ak0"] = p_mel + p_k_ak0
    for rho in (1, 3, 5, 10, 20):
        out_df[f"r_rho{rho}_ak1"] = (rho * p_mel + p_k_ak1) / (rho * p_mel + p_k_ak1 + p_b_ak1)
        out_df[f"r_rho{rho}_ak0"] = (rho * p_mel + p_k_ak0) / (rho * p_mel + p_k_ak0 + p_b_ak0)

    # Also save per-backbone summed head_11class probabilities for comparison
    for bk in ("dermfm_zero", "dermlip_panderm", "dinov2_vitb14"):
        p11_b = softmax(z11_by_bk[bk] / t11_by_bk[bk], axis=-1)
        out_df[f"p_mal11_{bk}"] = p11_b[:, MAL_AK1_IDXS].sum(axis=-1)
        out_df[f"l_mel_{bk}"] = z11_by_bk[bk][:, MEL_IDX]
        out_df[f"p_mal_bin_{bk}"] = expit(zmal_by_bk[bk] / float(stats_prev["option_a_v2_stats"]["matched_749_val_temperature"][bk]["t_matched_749"]))

    # Harmonized endpoint labels
    is_ak = out_df["dx_11class"].astype(str) == "akiec"
    out_df["y_native"] = out_df["malignancy_binary"].astype(int)
    out_df["y_ak1"] = ((out_df["malignancy_binary"] == 1) | is_ak).astype(int)
    out_df["y_ak0"] = ((out_df["malignancy_binary"] == 1) & (~is_ak)).astype(int)

    out_df.to_parquet(OUT_PARQUET, index=False)
    meta = {
        "repro_max_abs_err_p_mal": repro_max_err,
        "n_val_11class_746": int(val_11_mask.sum()),
        "n_val_11class_749": int(val_11_mask_749.sum()),
        "t11_eq_746": t11_746,
        "t11_eq_749": t11_749,
        "t11_by_backbone_746": t11_by_bk,
    }
    return out_df, meta


def _audit_subspace_collapse(df: pd.DataFrame) -> dict[str, Any]:
    """Audit Binary-Head Subspace Collapse: Mel-vs-Benign + within-archive & harmonized AK endpoints."""
    in_scope = (df["biopsy_proven"] == True) & (df["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    te = df[(df["split"] == "test") & in_scope].copy()

    # 1. Melanoma vs Benign (native benign: y_native == 0 vs dx_11class == 'mel')
    mvb = te[(te["dx_11class"].astype(str) == "mel") | (te["y_native"] == 0)].copy()
    mvb["y_mel"] = (mvb["dx_11class"].astype(str) == "mel").astype(int)

    cohorts_mvb = {
        "OVERALL": mvb,
        "TIER_A_INTERNAL": mvb[mvb["source_dataset"].isin(TIER_A_DS)],
        "TIER_B_EXTERNAL": mvb[mvb["source_dataset"].isin(TIER_B_DS)],
        "CLINICAL_ONLY": mvb[mvb["modality"].astype(str).str.upper() == "CLINICAL"],
        "FST_I_III": mvb[mvb["fst_clinician"].isin([1, 2, 3])],
        "FST_IV_VI": mvb[mvb["fst_clinician"].isin([4, 5, 6])],
        "ACRAL_GLABROUS": mvb[mvb["anatomical_domain"].astype(str) == "ACRAL_GLABROUS"],
    }
    mvb_out: dict[str, Any] = {}
    dl_raw, bt_raw = {}, {}
    for ck, sub in cohorts_mvb.items():
        y = sub["y_mel"].to_numpy(int)
        g = sub["patient_uid"].astype(str).to_numpy()
        s_bin = sub["p_mal"].to_numpy(float)
        s_lmel = sub["l_mel_eq"].to_numpy(float)
        s_pmel = sub["p_mel_eq"].to_numpy(float)
        a_bin = float(roc_auc_score(y, s_bin))
        lo_b, hi_b = _cluster_boot_ci(y, s_bin, g, n_boot=2000, seed=42)
        a_lm = float(roc_auc_score(y, s_lmel))
        lo_m, hi_m = _cluster_boot_ci(y, s_lmel, g, n_boot=2000, seed=42)
        a_pm = float(roc_auc_score(y, s_pmel))
        p_dl = _delong_two_sample_p(y, s_lmel, s_bin)
        p_bt = _cluster_boot_p(y, s_lmel, s_bin, g, n_boot=2000, seed=42)
        dl_raw[ck] = p_dl
        bt_raw[ck] = p_bt
        mvb_out[ck] = {
            "n_mel": int(y.sum()),
            "n_ben": int((y == 0).sum()),
            "binary_p_mal_auroc": a_bin,
            "binary_p_mal_ci": [lo_b, hi_b],
            "head11_l_mel_auroc": a_lm,
            "head11_l_mel_ci": [lo_m, hi_m],
            "head11_p_mel_auroc": a_pm,
            "delta_auroc": float(a_lm - a_bin),
            "delong_raw_p": p_dl,
            "cluster_boot_raw_p": p_bt,
        }
    dl_holm = _holm_adjust(dl_raw)
    bt_holm = _holm_adjust(bt_raw)
    for ck in mvb_out:
        mvb_out[ck]["delong_holm_p"] = dl_holm[ck]
        mvb_out[ck]["cluster_boot_holm_p"] = bt_holm[ck]

    # 2. Within-archive + Macro-average + Cohorts across Native, Harmonized AK=1, Harmonized AK=0
    endpoints = {}
    for ep_name, y_col, score_11, score_r3 in [
        ("native", "y_native", "p_mal11_ak1", "r_rho3_ak1"),
        ("harmonized_ak1", "y_ak1", "p_mal11_ak1", "r_rho3_ak1"),
        ("harmonized_ak0_invasive", "y_ak0", "p_mal11_ak0", "r_rho3_ak0"),
    ]:
        ep_res: dict[str, Any] = {"by_archive": {}, "cohorts": {}}
        arch_bin, arch_11, arch_r3 = [], [], []
        tb_bin, tb_11, tb_r3 = [], [], []
        for ds in ALL_DS:
            sub = te[te["source_dataset"] == ds]
            y = sub[y_col].to_numpy(int)
            a_b = float(roc_auc_score(y, sub["p_mal"]))
            a_11 = float(roc_auc_score(y, sub[score_11]))
            a_r3 = float(roc_auc_score(y, sub[score_r3]))
            ep_res["by_archive"][ds] = {
                "n": int(len(sub)),
                "n_pos": int(y.sum()),
                "binary_p_mal": a_b,
                "head11_sum": a_11,
                "head11_r_rho3": a_r3,
                "delta_sum": float(a_11 - a_b),
                "delta_r3": float(a_r3 - a_b),
            }
            arch_bin.append(a_b)
            arch_11.append(a_11)
            arch_r3.append(a_r3)
            if ds in TIER_B_DS:
                tb_bin.append(a_b)
                tb_11.append(a_11)
                tb_r3.append(a_r3)
        ep_res["macro_7archive"] = {
            "binary_p_mal": float(np.mean(arch_bin)),
            "head11_sum": float(np.mean(arch_11)),
            "head11_r_rho3": float(np.mean(arch_r3)),
        }
        ep_res["macro_3tierb"] = {
            "binary_p_mal": float(np.mean(tb_bin)),
            "head11_sum": float(np.mean(tb_11)),
            "head11_r_rho3": float(np.mean(tb_r3)),
        }
        for ck, csub in [
            ("OVERALL", te),
            ("TIER_A_INTERNAL", te[te["source_dataset"].isin(TIER_A_DS)]),
            ("TIER_B_EXTERNAL", te[te["source_dataset"].isin(TIER_B_DS)]),
            ("FST_I_III", te[te["fst_clinician"].isin([1, 2, 3])]),
            ("FST_IV_VI", te[te["fst_clinician"].isin([4, 5, 6])]),
            ("ACRAL_GLABROUS", te[te["anatomical_domain"].astype(str) == "ACRAL_GLABROUS"]),
        ]:
            y = csub[y_col].to_numpy(int)
            g = csub["patient_uid"].astype(str).to_numpy()
            a_b = float(roc_auc_score(y, csub["p_mal"]))
            a_11 = float(roc_auc_score(y, csub[score_11]))
            lo11, hi11 = _cluster_boot_ci(y, csub[score_11].to_numpy(float), g, n_boot=2000, seed=42)
            a_r3 = float(roc_auc_score(y, csub[score_r3]))
            lor3, hir3 = _cluster_boot_ci(y, csub[score_r3].to_numpy(float), g, n_boot=2000, seed=42)
            p_dl = _delong_two_sample_p(y, csub[score_11].to_numpy(float), csub["p_mal"].to_numpy(float))
            p_bt = _cluster_boot_p(y, csub[score_11].to_numpy(float), csub["p_mal"].to_numpy(float), g, n_boot=2000, seed=42)
            cal_11 = _cal_metrics(y, csub[score_11].to_numpy(float))
            ap_11 = float(average_precision_score(y, csub[score_11].to_numpy(float)))
            ep_res["cohorts"][ck] = {
                "n": int(len(csub)),
                "n_pos": int(y.sum()),
                "binary_p_mal": a_b,
                "head11_sum": a_11,
                "head11_sum_ci": [lo11, hi11],
                "head11_sum_auprc": ap_11,
                "head11_sum_cal": cal_11,
                "head11_r_rho3": a_r3,
                "head11_r_rho3_ci": [lor3, hir3],
                "delong_p_11_vs_bin": p_dl,
                "boot_p_11_vs_bin": p_bt,
            }
        endpoints[ep_name] = ep_res

    # Per-backbone improvement check (Overall native & AK=1)
    by_bk = {}
    for bk in ("dermfm_zero", "dermlip_panderm", "dinov2_vitb14"):
        by_bk[bk] = {
            "binary_native": float(roc_auc_score(te["y_native"], te[f"p_mal_bin_{bk}"])),
            "head11_native": float(roc_auc_score(te["y_native"], te[f"p_mal11_{bk}"])),
            "binary_ak1": float(roc_auc_score(te["y_ak1"], te[f"p_mal_bin_{bk}"])),
            "head11_ak1": float(roc_auc_score(te["y_ak1"], te[f"p_mal11_{bk}"])),
        }

    return {
        "melanoma_vs_benign": mvb_out,
        "endpoints": endpoints,
        "by_backbone_overall": by_bk,
    }


def _severity_crc_q1(
    scores_mal: np.ndarray,
    is_mel: np.ndarray,
    alpha_sev: float,
    w_mel: float,
) -> float:
    """Exact zero-split severity-weighted CRC threshold + standard Vovk FNR floor.

    With normalized weights u_i = w_i / W in (0, 1] (w_mel = W >= 1, w_other = 1),
    controls BOTH unweighted FNR <= alpha_sev (Vovk) AND severity-weighted FNR:
        (1 + sum_i u_i * I[s_i > q]) / (1 + sum_i u_i) <= alpha_sev.
    Reduces identically to Vovk S_(k) when w_mel = 1.0, and smoothly interpolates
    to exact melanoma-only Vovk clamping as w_mel -> infinity.
    """
    n = len(scores_mal)
    if n == 0:
        return 1.0
    q_vovk = _vovk_q(scores_mal, alpha_sev)
    if w_mel <= 1.0 + 1e-12:
        return q_vovk
    W = float(w_mel)
    u = np.where(is_mel, 1.0, 1.0 / W)
    tot_u = float(u.sum())
    if (1.0 / (1.0 + tot_u)) > alpha_sev:
        return 1.0
    order = np.argsort(scores_mal)
    s_sorted = scores_mal[order]
    u_sorted = u[order]
    uniq_s = np.unique(s_sorted)
    cum_u = np.cumsum(u_sorted)
    q_crc = 1.0
    for cand in uniq_s:
        r_idx = int(np.searchsorted(s_sorted, cand, side="right"))
        loss_sum = tot_u - (float(cum_u[r_idx - 1]) if r_idx > 0 else 0.0)
        if (1.0 + loss_sum) / (1.0 + tot_u) <= alpha_sev + 1e-12:
            q_crc = float(cand)
            break
    return float(max(q_vovk, q_crc))


def _eval_per_archive_crc_and_cluster(df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate Exact Zero-Split Per-Archive Severity-Weighted CRC + Exact Patient-Cluster Conformal Calibration."""
    in_scope = (df["biopsy_proven"] == True) & (df["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    cal_all = df[(df["split"] == "cal") & in_scope].copy()
    te_all = df[(df["split"] == "test") & in_scope].copy()

    def _skeys(sub: pd.DataFrame) -> list[str]:
        fsts = _fst_list(sub)
        return [
            build_conformal_stratum_key(
                Modality(str(r["modality"])),
                AnatomicalDomain(str(r["anatomical_domain"])),
                fst,
                fst_stratified_dermoscopy_enabled=True,
            )
            for (_, r), fst in zip(sub.iterrows(), fsts)
        ]

    cal_all["_sk"] = _skeys(cal_all)
    te_all["_sk"] = _skeys(te_all)

    def _run_per_archive(
        score_col: str,
        y_col: str,
        w_mel: float = 1.0,
        alpha_fn: float = 0.05,
        alpha_fp: float = 0.15,
        cluster_mode: str = "lesion",  # "lesion" | "cluster_max" | "one_per_patient"
        seed: int = 42,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        disch_all = np.zeros(len(te_all), dtype=bool)
        abst_all = np.zeros(len(te_all), dtype=bool)
        clamped_all = np.zeros(len(te_all), dtype=bool)
        for ds in ALL_DS:
            c_ds = cal_all[cal_all["source_dataset"] == ds]
            t_idx = te_all["source_dataset"] == ds
            t_ds = te_all[t_idx]
            # Fit per-stratum q1, q0 strictly inside archive ds
            q1_map: dict[str, float] = {}
            q0_map: dict[str, float] = {}
            for sk, grp in c_ds.groupby("_sk"):
                m_grp = grp[grp[y_col] == 1]
                b_grp = grp[grp[y_col] == 0]
                if cluster_mode == "lesion":
                    s_m = 1.0 - m_grp[score_col].to_numpy(float)
                    is_mel = (m_grp["dx_11class"].astype(str) == "mel").to_numpy()
                    s_b = b_grp[score_col].to_numpy(float)
                elif cluster_mode == "cluster_max":
                    if len(m_grp):
                        tmp_m = m_grp.assign(_s=1.0 - m_grp[score_col].to_numpy(float), _mel=(m_grp["dx_11class"].astype(str) == "mel"))
                        pm = tmp_m.groupby("patient_uid").agg(_s=("_s", "max"), _mel=("_mel", "any"))
                        s_m = pm["_s"].to_numpy(float)
                        is_mel = pm["_mel"].to_numpy(bool)
                    else:
                        s_m, is_mel = np.array([]), np.array([], dtype=bool)
                    s_b = b_grp.groupby("patient_uid")[score_col].max().to_numpy(float) if len(b_grp) else np.array([])
                elif cluster_mode == "one_per_patient":
                    if len(m_grp):
                        idx_m = [int(rng.choice(g_idx)) for g_idx in m_grp.groupby("patient_uid").indices.values()]
                        sub_m = m_grp.iloc[idx_m]
                        s_m = 1.0 - sub_m[score_col].to_numpy(float)
                        is_mel = (sub_m["dx_11class"].astype(str) == "mel").to_numpy()
                    else:
                        s_m, is_mel = np.array([]), np.array([], dtype=bool)
                    if len(b_grp):
                        idx_b = [int(rng.choice(g_idx)) for g_idx in b_grp.groupby("patient_uid").indices.values()]
                        s_b = b_grp.iloc[idx_b][score_col].to_numpy(float)
                    else:
                        s_b = np.array([])
                else:
                    raise ValueError(cluster_mode)

                q1_map[str(sk)] = _severity_crc_q1(s_m, is_mel, alpha_fn, w_mel)
                q0_map[str(sk)] = _vovk_q(s_b, alpha_fp)

            p_t = t_ds[score_col].to_numpy(float)
            sk_t = t_ds["_sk"].tolist()
            q1_t = np.array([q1_map.get(sk, 1.0) for sk in sk_t], dtype=float)
            q0_t = np.array([q0_map.get(sk, 1.0) for sk in sk_t], dtype=float)
            in_m = (1.0 - p_t) <= q1_t
            in_b = p_t <= q0_t
            disch_all[t_idx.to_numpy()] = in_b & (~in_m)
            abst_all[t_idx.to_numpy()] = (in_b & in_m) | ((~in_b) & (~in_m))
            clamped_all[t_idx.to_numpy()] = q1_t >= 1.0 - 1e-12

        y_t = te_all[y_col].to_numpy(int)
        pids_t = te_all["patient_uid"].astype(str).to_numpy()
        is_mel_t = (te_all["dx_11class"].astype(str) == "mel").to_numpy()
        is_tb = te_all["source_dataset"].isin(TIER_B_DS).to_numpy()
        is_clin = (te_all["modality"].astype(str).str.upper() == "CLINICAL").to_numpy()
        is_f46 = te_all["fst_clinician"].isin([4, 5, 6]).to_numpy()
        is_acr = (te_all["anatomical_domain"].astype(str) == "ACRAL_GLABROUS").to_numpy()
        is_no_ddi2 = (te_all["source_dataset"] != "ddi2").to_numpy()

        def _m(mask: np.ndarray) -> dict[str, Any]:
            ym = y_t[mask]
            dm = disch_all[mask]
            am = abst_all[mask]
            cm = clamped_all[mask]
            pm = pids_t[mask]
            fn = int(((ym == 1) & dm).sum())
            tn = int(((ym == 0) & dm).sum())
            nm = int((ym == 1).sum())
            nb = int((ym == 0).sum())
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
                "sens": float(1.0 - fn / max(1, nm)),
                "fn": fn,
                "patient_sens": p_sens,
                "patient_fn": p_fn,
                "patient_n_mal": p_nm,
                "spec": float(tn / max(1, nb)),
                "tn": tn,
                "abst": float(am.mean()),
                "rb": float(1.0 - (fn + tn) / max(1, len(ym))),
                "clamped_frac": float(cm.mean()),
            }

        mel_fn_all = int((is_mel_t & disch_all).sum())
        mel_fn_tb = int((is_mel_t & is_tb & disch_all).sum())
        mel_fn_clin = int((is_mel_t & is_clin & disch_all).sum())
        mel_fn_f46 = int((is_mel_t & is_f46 & disch_all).sum())
        mel_fn_acr = int((is_mel_t & is_acr & disch_all).sum())
        mel_pat_df = pd.DataFrame({"pid": pids_t[is_mel_t], "missed": disch_all[is_mel_t]})
        mel_pat_miss = mel_pat_df.groupby("pid")["missed"].any()

        return {
            "overall": _m(np.ones(len(te_all), dtype=bool)),
            "tier_a": _m(~is_tb),
            "tier_b": _m(is_tb),
            "clinical_only": _m(is_clin),
            "fst_iv_vi": _m(is_f46),
            "acral": _m(is_acr),
            "excl_ddi2": _m(is_no_ddi2),
            "melanoma": {
                "all_sens": float(1.0 - mel_fn_all / max(1, int(is_mel_t.sum()))),
                "all_fn": mel_fn_all,
                "all_n": int(is_mel_t.sum()),
                "patient_all_sens": float(1.0 - int(mel_pat_miss.sum()) / max(1, len(mel_pat_miss))),
                "patient_all_fn": int(mel_pat_miss.sum()),
                "patient_all_n": int(len(mel_pat_miss)),
                "tier_b_sens": float(1.0 - mel_fn_tb / max(1, int((is_mel_t & is_tb).sum()))),
                "tier_b_fn": mel_fn_tb,
                "tier_b_n": int((is_mel_t & is_tb).sum()),
                "clinical_sens": float(1.0 - mel_fn_clin / max(1, int((is_mel_t & is_clin).sum()))),
                "clinical_fn": mel_fn_clin,
                "fst_iv_vi_sens": float(1.0 - mel_fn_f46 / max(1, int((is_mel_t & is_f46).sum()))),
                "acral_sens": float(1.0 - mel_fn_acr / max(1, int((is_mel_t & is_acr).sum()))),
            },
        }

    # 1. Complete 2x2 Factorial Severity-Weighted CRC sweep (score x w_mel, zero-split, strictly per-archive!)
    crc_sweep = {}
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
        crc_sweep[label] = {
            "lesion": _run_per_archive(scol, "y_native", w_mel=w_mel, cluster_mode="lesion"),
            "cluster_max": _run_per_archive(scol, "y_native", w_mel=w_mel, cluster_mode="cluster_max"),
        }

    # Also evaluate exact zero-split Severity-Weighted CRC on Harmonized AK=1 and Harmonized AK=0!
    crc_harmonized = {
        "ak1_binary_base": _run_per_archive("p_mal", "y_ak1", w_mel=1.0, cluster_mode="cluster_max"),
        "ak1_crc_rho10_w10": _run_per_archive("r_rho10_ak1", "y_ak1", w_mel=10.0, cluster_mode="cluster_max"),
        "ak0_binary_base": _run_per_archive("p_mal", "y_ak0", w_mel=1.0, cluster_mode="cluster_max"),
        "ak0_crc_rho10_w10": _run_per_archive("r_rho10_ak0", "y_ak0", w_mel=10.0, cluster_mode="cluster_max"),
    }

    # 2. 100-draw 1-lesion-per-patient calibration stability (Dunn et al. 2023)
    dunn_summary = {}
    for key, scol, w_mel in [("binary_base", "p_mal", 1.0), ("head11_crc_rho10_w10", "r_rho10_ak1", 10.0)]:
        ov_sens, ov_spec, tb_sens, tb_spec, mel_sens = [], [], [], [], []
        for s_i in range(100):
            res = _run_per_archive(scol, "y_native", w_mel=w_mel, cluster_mode="one_per_patient", seed=100 + s_i)
            ov_sens.append(res["overall"]["sens"])
            ov_spec.append(res["overall"]["spec"])
            tb_sens.append(res["tier_b"]["sens"])
            tb_spec.append(res["tier_b"]["spec"])
            mel_sens.append(res["melanoma"]["all_sens"])
        dunn_summary[key] = {
            "n_draws": 100,
            "ov_sens_mean": float(np.mean(ov_sens)),
            "ov_sens_sd": float(np.std(ov_sens, ddof=1)),
            "ov_spec_mean": float(np.mean(ov_spec)),
            "ov_spec_sd": float(np.std(ov_spec, ddof=1)),
            "tb_sens_mean": float(np.mean(tb_sens)),
            "tb_sens_sd": float(np.std(tb_sens, ddof=1)),
            "tb_spec_mean": float(np.mean(tb_spec)),
            "tb_spec_sd": float(np.std(tb_spec, ddof=1)),
            "mel_sens_mean": float(np.mean(mel_sens)),
            "mel_sens_sd": float(np.std(mel_sens, ddof=1)),
        }

    return {
        "per_archive_crc_sweep": crc_sweep,
        "crc_harmonized_endpoints": crc_harmonized,
        "patient_cluster_100draw_dunn": dunn_summary,
    }


def _mlls_em_prior(p_src_scores: np.ndarray, pi_src: float, max_iter: int = 200) -> tuple[float, np.ndarray]:
    """Unlabeled Maximum Likelihood Label Shift (Saerens et al. 2002 / Alexandari et al. 2020) EM."""
    p = np.clip(p_src_scores, 1e-6, 1.0 - 1e-6)
    pi_t = float(pi_src)
    for _ in range(max_iter):
        num = p * (pi_t / pi_src)
        den = num + (1.0 - p) * ((1.0 - pi_t) / (1.0 - pi_src))
        q = num / np.clip(den, 1e-12, None)
        pi_new = float(np.clip(np.mean(q), 1e-4, 1.0 - 1e-4))
        if abs(pi_new - pi_t) < 1e-7:
            pi_t = pi_new
            break
        pi_t = pi_new
    num = p * (pi_t / pi_src)
    den = num + (1.0 - p) * ((1.0 - pi_t) / (1.0 - pi_src))
    return pi_t, num / np.clip(den, 1e-12, None)


def _eval_lscp_for_score(src_cal: pd.DataFrame, tb_all: pd.DataFrame, score_col: str) -> dict[str, Any]:
    """Label-Shift CP (Podkopaev & Ramdas 2021) for a specified probability score column."""
    pi_src = float(src_cal["y_native"].mean())
    src_p = src_cal[score_col].to_numpy(float)
    src_y = src_cal["y_native"].to_numpy(int)

    lscp_out: dict[str, Any] = {"score_col": score_col, "pi_src_tier_a_cal": pi_src, "targets": {}}
    for tname, tdf in [
        ("MRA_MIDAS", tb_all[tb_all["source_dataset"] == "mra_midas"]),
        ("TIER_B_POOLED", tb_all),
        ("DDI", tb_all[tb_all["source_dataset"] == "ddi"]),
        ("DDI2", tb_all[tb_all["source_dataset"] == "ddi2"]),
        ("FST_IV_VI", tb_all[tb_all["fst_clinician"].isin([4, 5, 6])]),
    ]:
        yt = tdf["y_native"].to_numpy(int)
        pt = tdf[score_col].to_numpy(float)
        is_mel = (tdf["dx_11class"].astype(str) == "mel").to_numpy()
        is_f46 = tdf["fst_clinician"].isin([4, 5, 6]).to_numpy()

        pi_hat, p_ls_tgt = _mlls_em_prior(pt, pi_src)
        num_s = np.clip(src_p, 1e-6, 1 - 1e-6) * (pi_hat / pi_src)
        den_s = num_s + (1.0 - np.clip(src_p, 1e-6, 1 - 1e-6)) * ((1.0 - pi_hat) / (1.0 - pi_src))
        p_ls_src = num_s / np.clip(den_s, 1e-12, None)

        raw_cal = _cal_metrics(yt, pt)
        ls_cal = _cal_metrics(yt, p_ls_tgt)

        w1 = pi_hat / pi_src
        w0 = (1.0 - pi_hat) / (1.0 - pi_src)
        s_cal_true = np.where(src_y == 1, 1.0 - p_ls_src, p_ls_src)
        w_cal_true = np.where(src_y == 1, w1, w0)
        q_marg_y1 = weighted_conformal_quantile(s_cal_true, w_cal_true, w1, alpha=0.05)
        q_marg_y0 = weighted_conformal_quantile(s_cal_true, w_cal_true, w0, alpha=0.05)
        in_1 = (1.0 - p_ls_tgt) <= q_marg_y1
        in_0 = p_ls_tgt <= q_marg_y0
        covered = np.where(yt == 1, in_1, in_0)
        disch = in_0 & (~in_1)
        fn = int(((yt == 1) & disch).sum())
        tn = int(((yt == 0) & disch).sum())
        mel_fn = int((is_mel & disch).sum())
        f46_m = (yt == 1) & is_f46
        f46_fn = int((f46_m & disch).sum())

        q1_lc_ls = _vovk_q(1.0 - p_ls_src[src_y == 1], 0.05)
        q1_lc_raw = _vovk_q(1.0 - src_p[src_y == 1], 0.05)
        miss_lc_ls = int(((yt == 1) & ((1.0 - p_ls_tgt) > q1_lc_ls)).sum())
        miss_lc_raw = int(((yt == 1) & ((1.0 - pt) > q1_lc_raw)).sum())

        t_mods = tdf["modality"].astype(str).to_numpy()
        s_mods = src_cal["modality"].astype(str).to_numpy()
        ms_cov = np.zeros(len(tdf), dtype=bool)
        ms_disch = np.zeros(len(tdf), dtype=bool)
        for mod_val in np.unique(t_mods):
            tm = t_mods == mod_val
            sm = s_mods == mod_val
            if sm.sum() < 20 or len(np.unique(src_y[sm])) < 2:
                sm = np.ones(len(src_cal), dtype=bool)
            pi_s_m = float(src_y[sm].mean())
            p_s_m = src_p[sm]
            y_s_m = src_y[sm]
            pi_h_m, p_ls_t_m = _mlls_em_prior(pt[tm], pi_s_m)
            num_sm = np.clip(p_s_m, 1e-6, 1 - 1e-6) * (pi_h_m / pi_s_m)
            den_sm = num_sm + (1.0 - np.clip(p_s_m, 1e-6, 1 - 1e-6)) * ((1.0 - pi_h_m) / (1.0 - pi_s_m))
            p_ls_s_m = num_sm / np.clip(den_sm, 1e-12, None)
            w1_m = pi_h_m / pi_s_m
            w0_m = (1.0 - pi_h_m) / (1.0 - pi_s_m)
            s_cal_m = np.where(y_s_m == 1, 1.0 - p_ls_s_m, p_ls_s_m)
            w_cal_m = np.where(y_s_m == 1, w1_m, w0_m)
            qm1 = weighted_conformal_quantile(s_cal_m, w_cal_m, w1_m, alpha=0.05)
            qm0 = weighted_conformal_quantile(s_cal_m, w_cal_m, w0_m, alpha=0.05)
            in1_m = (1.0 - p_ls_t_m) <= qm1
            in0_m = p_ls_t_m <= qm0
            ms_cov[tm] = np.where(yt[tm] == 1, in1_m, in0_m)
            ms_disch[tm] = in0_m & (~in1_m)
        ms_fn = int(((yt == 1) & ms_disch).sum())
        ms_tn = int(((yt == 0) & ms_disch).sum())

        lscp_out["targets"][tname] = {
            "n": int(len(tdf)),
            "pi_true": float(yt.mean()),
            "pi_mlls_est": pi_hat,
            "w0_over_w1": float(w0 / max(1e-12, w1)),
            "raw_brier": raw_cal["brier"],
            "raw_ece": raw_cal["ece"],
            "mlls_brier": ls_cal["brier"],
            "mlls_ece": ls_cal["ece"],
            "marginal_lscp_coverage": float(covered.mean()),
            "marginal_lscp_sens": float(1.0 - fn / max(1, int((yt == 1).sum()))),
            "marginal_lscp_spec": float(tn / max(1, int((yt == 0).sum()))),
            "marginal_lscp_mel_sens": float(1.0 - mel_fn / max(1, int(is_mel.sum()))) if is_mel.sum() > 0 else None,
            "marginal_lscp_fst46_sens": float(1.0 - f46_fn / max(1, int(f46_m.sum()))) if f46_m.sum() > 0 else None,
            "label_cond_lscp_exact_diff_fn": int(miss_lc_ls - miss_lc_raw),
            "modality_stratified_lscp_coverage": float(ms_cov.mean()),
            "modality_stratified_lscp_sens": float(1.0 - ms_fn / max(1, int((yt == 1).sum()))),
            "modality_stratified_lscp_spec": float(ms_tn / max(1, int((yt == 0).sum()))),
        }
    return lscp_out


def _eval_nexcp_harmonized(src_cal: pd.DataFrame, tb_all: pd.DataFrame, score_col: str) -> dict[str, Any]:
    """Harmonized Mondrian Nonexchangeable CP (Barber et al. 2023) with exact within-modality fallback
    matching shift_conformal.py AND per-stratum decay clocks (eliminating cross-stratum clock decay)."""
    src_p = src_cal[score_col].to_numpy(float)
    src_y = src_cal["y_native"].to_numpy(int)
    src_mod = src_cal["modality"].astype(str).to_numpy()
    src_dom = src_cal["anatomical_domain"].astype(str).to_numpy()
    src_sk = np.asarray([
        build_conformal_stratum_key(Modality(str(m)), AnatomicalDomain(str(d)), f, fst_stratified_dermoscopy_enabled=False)
        for m, d, f in zip(src_cal["modality"], src_cal["anatomical_domain"], _fst_list(src_cal))
    ])

    def _resolve_bucket(sk: str, mod_str: str, dom_str: str) -> tuple[str, np.ndarray]:
        idx = np.flatnonzero(src_sk == sk)
        if len(idx) > 0:
            return sk, idx
        idx_md = np.flatnonzero((src_mod == mod_str) & (src_dom == dom_str))
        if len(idx_md) > 0:
            return f"FB_MD::{mod_str}|{dom_str}", idx_md
        idx_m = np.flatnonzero(src_mod == mod_str)
        if len(idx_m) > 0:
            return f"FB_M::{mod_str}", idx_m
        return "FB_GLOBAL", np.arange(len(src_sk))

    bucket_cache: dict[tuple[str, str, str], tuple[str, list[float], float]] = {}

    def _get_bucket_info(sk: str, mod_str: str, dom_str: str) -> tuple[str, list[float], float]:
        key = (sk, mod_str, dom_str)
        if key not in bucket_cache:
            bkey, cidx = _resolve_bucket(sk, mod_str, dom_str)
            cy = src_y[cidx]
            cp = src_p[cidx]
            s_mal = (1.0 - cp[cy == 1]).tolist()
            q0 = _vovk_q(cp[cy == 0], 0.15)
            bucket_cache[key] = (bkey, s_mal, q0)
        return bucket_cache[key]

    nexcp_out: dict[str, Any] = {}
    for tname, tdf in [
        ("MRA_MIDAS", tb_all[tb_all["source_dataset"] == "mra_midas"]),
        ("TIER_B_POOLED", tb_all),
        ("DDI", tb_all[tb_all["source_dataset"] == "ddi"]),
        ("DDI2", tb_all[tb_all["source_dataset"] == "ddi2"]),
        ("FST_IV_VI", tb_all[tb_all["fst_clinician"].isin([4, 5, 6])]),
    ]:
        pats = tdf["patient_uid"].astype(str).unique().tolist()
        pat_to_idx = {p: np.where(tdf["patient_uid"].astype(str).to_numpy() == p)[0] for p in pats}
        yt_arr = tdf["y_native"].to_numpy(int)
        pt_arr = tdf[score_col].to_numpy(float)
        mod_arr = tdf["modality"].astype(str).tolist()
        dom_arr = tdf["anatomical_domain"].astype(str).tolist()
        fst_arr = _fst_list(tdf)
        sk_arr = [
            build_conformal_stratum_key(Modality(m), AnatomicalDomain(d), f, fst_stratified_dermoscopy_enabled=False)
            for m, d, f in zip(mod_arr, dom_arr, fst_arr)
        ]
        binfo_arr = [_get_bucket_info(sk, m, d) for sk, m, d in zip(sk_arr, mod_arr, dom_arr)]

        nexcp_out[tname] = {}
        for regime, pi_aud in [("selective_0pct", 0.0), ("ipw_heuristic_10pct", 0.10)]:
            nexcp_out[tname][regime] = {}
            for rho_dec in (0.99, 0.995):
                sens_runs, spec_runs, frz_runs, aud_runs = [], [], [], []
                for perm_i in range(20):
                    rng = np.random.default_rng(42 + perm_i)
                    order_p = rng.permutation(pats)
                    idx_stream = np.concatenate([pat_to_idx[p] for p in order_p])
                    tgt_scores_by_b: dict[str, list[float]] = {}
                    tgt_ages_by_b: dict[str, list[int]] = {}
                    tgt_mult_by_b: dict[str, list[float]] = {}
                    step_by_b: dict[str, int] = {}
                    fn, tn, n_aud, n_frz = 0, 0, 0, 0
                    delay = 10
                    pending: list[tuple[int, str, float, int, bool, bool]] = []
                    for pos, ix in enumerate(idx_stream):
                        while pending and pending[0][0] <= pos:
                            _, bk_fb, sc_fb, y_fb, ref_fb, aud_fb = pending.pop(0)
                            if y_fb == 1 and (ref_fb or aud_fb):
                                step_by_b[bk_fb] = step_by_b.get(bk_fb, 0) + 1
                                tgt_scores_by_b.setdefault(bk_fb, []).append(sc_fb)
                                tgt_ages_by_b.setdefault(bk_fb, []).append(step_by_b[bk_fb])
                                tgt_mult_by_b.setdefault(bk_fb, []).append(1.0 if ref_fb else (1.0 / pi_aud))
                        bkey_cur, src_cur, q0_cur = binfo_arr[ix]
                        cur_step = step_by_b.get(bkey_cur, 0)
                        t_sc = tgt_scores_by_b.get(bkey_cur, [])
                        t_ag = tgt_ages_by_b.get(bkey_cur, [])
                        t_ml = tgt_mult_by_b.get(bkey_cur, [])
                        scores_comb = np.asarray(src_cur + t_sc, dtype=float)
                        ages_comb = np.asarray([0] * len(src_cur) + t_ag, dtype=float)
                        mult_comb = np.asarray([1.0] * len(src_cur) + t_ml, dtype=float)
                        w_nex = mult_comb * (rho_dec ** (cur_step - ages_comb))
                        q1_t = weighted_conformal_quantile(scores_comb, w_nex, 1.0, alpha=0.05)
                        if q1_t >= 1.0 - 1e-12:
                            n_frz += 1
                        pv = float(pt_arr[ix])
                        yv = int(yt_arr[ix])
                        in_m = (1.0 - pv) <= q1_t
                        in_b = pv <= q0_cur
                        disch = bool(in_b and not in_m)
                        aud = bool(disch and (pi_aud > 0.0) and (rng.random() < pi_aud))
                        if aud:
                            n_aud += 1
                        if yv == 1 and disch:
                            fn += 1
                        if yv == 0 and disch and (not aud):
                            tn += 1
                        pending.append((pos + delay, bkey_cur, 1.0 - pv, yv, not disch, aud))
                    nm = int((yt_arr == 1).sum())
                    nb = int((yt_arr == 0).sum())
                    sens_runs.append(1.0 - fn / max(1, nm))
                    spec_runs.append(tn / max(1, nb))
                    frz_runs.append(n_frz / len(idx_stream))
                    aud_runs.append(float(n_aud))
                nexcp_out[tname][regime][f"rho_{rho_dec}"] = {
                    "sens_mean": float(np.mean(sens_runs)),
                    "sens_sd": float(np.std(sens_runs, ddof=1)),
                    "eff_spec_mean": float(np.mean(spec_runs)),
                    "eff_spec_sd": float(np.std(spec_runs, ddof=1)),
                    "freeze_frac_mean": float(np.mean(frz_runs)),
                    "n_discharges_audited_mean": float(np.mean(aud_runs)),
                }
    return nexcp_out


def _eval_lowshot_harmonized(tb_all: pd.DataFrame, score_col: str) -> dict[str, Any]:
    """Regime 4: Harmonized Low-Shot Local Calibration Curve (fst_stratified_dermoscopy_enabled=False)."""
    lowshot_harm: dict[str, Any] = {}
    for target_name, sub_df in [
        ("MRA_MIDAS", tb_all[tb_all["source_dataset"] == "mra_midas"].reset_index(drop=True)),
        ("FST_IV_VI", tb_all[tb_all["fst_clinician"].isin([4, 5, 6])].reset_index(drop=True)),
    ]:
        pats_u = sub_df["patient_uid"].astype(str).unique()
        lowshot_harm[target_name] = {}
        for bud_lbl, bud_n in [("25", 25), ("50", 50), ("100", 100), ("200", 200), ("50pct", -1)]:
            sens_l, spec_l = [], []
            for d_i in range(20):
                rng_l = np.random.default_rng(1000 + d_i)
                perm_p = rng_l.permutation(pats_u)
                cal_pids = set()
                n_acc = 0
                target_n = len(sub_df) // 2 if bud_n < 0 else bud_n
                p_counts = sub_df["patient_uid"].astype(str).value_counts().to_dict()
                for p_id in perm_p:
                    if n_acc >= target_n:
                        break
                    cal_pids.add(str(p_id))
                    n_acc += int(p_counts[str(p_id)])
                m_c = sub_df["patient_uid"].astype(str).isin(cal_pids).to_numpy()
                c_df = sub_df[m_c]
                t_df = sub_df[~m_c]
                if len(t_df) == 0 or c_df["y_native"].nunique() < 2:
                    continue
                cal_h = MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=False)
                cal_h.fit(
                    c_df[score_col].to_numpy(float),
                    c_df["y_native"].to_numpy(int),
                    [Modality(str(x)) for x in c_df["modality"]],
                    [AnatomicalDomain(str(x)) for x in c_df["anatomical_domain"]],
                    _fst_list(c_df),
                )
                yt_h = t_df["y_native"].to_numpy(int)
                pt_h = t_df[score_col].to_numpy(float)
                mods_h = [Modality(str(x)) for x in t_df["modality"]]
                doms_h = [AnatomicalDomain(str(x)) for x in t_df["anatomical_domain"]]
                fsts_h = _fst_list(t_df)
                disch_h = np.zeros(len(t_df), dtype=bool)
                for ii in range(len(t_df)):
                    pred_ii = cal_h.predict(float(pt_h[ii]), mods_h[ii], doms_h[ii], fsts_h[ii])
                    disch_h[ii] = (pred_ii.triage_action.value == "LOW_RISK_MONITOR")
                fn_h = int(((yt_h == 1) & disch_h).sum())
                tn_h = int(((yt_h == 0) & disch_h).sum())
                sens_l.append(1.0 - fn_h / max(1, int((yt_h == 1).sum())))
                spec_l.append(tn_h / max(1, int((yt_h == 0).sum())))
            lowshot_harm[target_name][bud_lbl] = {
                "sens_mean": float(np.mean(sens_l)),
                "sens_sd": float(np.std(sens_l, ddof=1)),
                "spec_mean": float(np.mean(spec_l)),
                "spec_sd": float(np.std(spec_l, ddof=1)),
            }
    return lowshot_harm


def _eval_four_regime_shift(df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate unified Four-Regime Shift Taxonomy on BOTH Head-11 P_11(mal) (Pillar 1-2 unified)
    and Equal-Logit binary head, with fixed Mondrian-harmonized per-stratum-clock NexCP & Beta-PAC bounds."""
    in_scope = (df["biopsy_proven"] == True) & (df["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    src_cal = df[(df["split"] == "cal") & in_scope & df["source_dataset"].isin(TIER_A_DS)].copy()
    tb_all = df[df["split"].isin(["cal", "test"]) & in_scope & df["source_dataset"].isin(TIER_B_DS)].copy()

    # 1. Equal-logit (binary head) LS-CP, fixed NexCP, and Regime 4 harmonized curve
    lscp_out = _eval_lscp_for_score(src_cal, tb_all, "p_mal")
    nexcp_out = _eval_nexcp_harmonized(src_cal, tb_all, "p_mal")
    lowshot_harm = _eval_lowshot_harmonized(tb_all, "p_mal")

    # 2. UNIFIED PILLAR 1-2: Complete 4-Regime Shift Taxonomy on Head-11 P_11(mal) (using DermFM-Zero 512-D z_joint)
    if "z_joint" in df.columns:
        df_h11_shift = df.copy()
    else:
        eq_df = pd.read_parquet(PROCESSED / "predictions_equal_logit_m749.parquet")[["lesion_uid", "z_joint"]]
        df_h11_shift = df.merge(eq_df, on="lesion_uid", how="left").copy()
    df_h11_shift["p_mal"] = df_h11_shift["p_mal11_ak1"].astype(float)
    df_h11_shift["malignancy_binary"] = df_h11_shift["y_native"].astype(int)
    h11_cal = df_h11_shift[(df_h11_shift["split"] == "cal") & in_scope & df_h11_shift["source_dataset"].isin(TIER_A_DS)].reset_index(drop=True)
    h11_tb = df_h11_shift[df_h11_shift["split"].isin(["cal", "test"]) & in_scope & df_h11_shift["source_dataset"].isin(TIER_B_DS)].reset_index(drop=True)

    h11_targets = {
        "TIER_B_POOLED": h11_tb,
        "MRA_MIDAS": h11_tb[h11_tb["source_dataset"] == "mra_midas"].reset_index(drop=True),
        "DDI": h11_tb[h11_tb["source_dataset"] == "ddi"].reset_index(drop=True),
        "DDI2": h11_tb[h11_tb["source_dataset"] == "ddi2"].reset_index(drop=True),
        "FST_IV_VI": h11_tb[h11_tb["fst_clinician"].isin([4, 5, 6])].reset_index(drop=True),
    }
    h11_wcp: dict[str, Any] = {}
    h11_aci: dict[str, Any] = {}
    for tname, tdf in h11_targets.items():
        h11_wcp[tname] = evaluate_wcp_on_target(h11_cal, tdf, alpha_fn=0.05, alpha_fp=0.15, n_splits=5, seed=42)
        h11_aci[tname] = {
            "oracle": run_online_aci_simulation(
                h11_cal, tdf, alpha_fn=0.05, alpha_fp=0.15, gamma=0.01, delay=10,
                n_perms=20, seed=42, feedback_mode="oracle", clip_lower=-1.0, clip_upper=1.0,
            ),
            "naive_selective": run_online_aci_simulation(
                h11_cal, tdf, alpha_fn=0.05, alpha_fp=0.15, gamma=0.01, delay=10,
                n_perms=20, seed=42, feedback_mode="naive_selective", clip_lower=-1.0, clip_upper=1.0,
            ),
            "ipw_audit_10pct": run_online_aci_simulation(
                h11_cal, tdf, alpha_fn=0.05, alpha_fp=0.15, gamma=0.01, delay=10,
                n_perms=20, seed=42, feedback_mode="ipw_audit", audit_rate=0.10, clip_lower=-1.0, clip_upper=1.0,
            ),
            "guarded_dr_bank_10pct": run_dr_aci_simulation(
                h11_cal, tdf, alpha_fn=0.05, alpha_fp=0.15, alpha0=0.01, gamma=0.01, delay=10,
                n_perms=20, seed=42, audit_rate=0.10,
                variance_scale_step=True, use_online_target_bank=True,
                require_non_degenerate_bank=True, clip_lower=-1.0, clip_upper=1.0,
            ),
        }
    h11_lscp = _eval_lscp_for_score(src_cal, tb_all, "p_mal11_ak1")
    h11_nexcp = _eval_nexcp_harmonized(src_cal, tb_all, "p_mal11_ak1")
    h11_lowshot = _eval_lowshot_harmonized(tb_all, "p_mal11_ak1")

    # 3. Beta-Order-Statistic PAC Local Accrual Bound (Vovk 2012, ACML) using consistent in-scope biopsy-proven patient prevalences!
    cohort_pat_stats = {}
    for cname, csub in [
        ("mra", tb_all[tb_all["source_dataset"] == "mra_midas"]),
        ("ddi", tb_all[tb_all["source_dataset"] == "ddi"]),
        ("fst46", tb_all[tb_all["fst_clinician"].isin([4, 5, 6])]),
        ("ddi2", tb_all[tb_all["source_dataset"] == "ddi2"]),
    ]:
        n_pat = csub["patient_uid"].nunique()
        n_mal_pat = int(csub.groupby("patient_uid")["y_native"].max().sum())
        cohort_pat_stats[cname] = {
            "pi_pat": float(n_mal_pat / max(1, n_pat)),
            "les_per_pat": float(len(csub) / max(1, n_pat)),
        }

    beta_law = []
    for n_m in (18, 19, 25, 30, 40, 59, 60, 78, 79, 80, 100, 150):
        k = int(np.ceil((n_m + 1) * 0.95))
        row_b: dict[str, Any] = {
            "n_cal_mal": n_m,
            "k": k,
            "clamped_deterministic": bool(k > n_m),
        }
        if k > n_m:
            row_b["expected_sens"] = 1.0
            row_b["pac_95_sens_floor"] = 1.0
            row_b["prob_overshoot_ge99"] = 1.0
        else:
            a_b, b_b = float(k), float(n_m + 1 - k)
            row_b["expected_sens"] = float(a_b / (a_b + b_b))
            row_b["pac_95_sens_floor"] = float(beta_dist.ppf(0.05, a_b, b_b))
            row_b["prob_overshoot_ge99"] = float(1.0 - beta_dist.cdf(0.99, a_b, b_b))
        for cname, st in cohort_pat_stats.items():
            row_b[f"patients_{cname}"] = int(np.ceil(n_m / st["pi_pat"]))
            row_b[f"biopsies_{cname}"] = int(np.ceil((n_m / st["pi_pat"]) * st["les_per_pat"]))
        beta_law.append(row_b)

    return {
        "label_shift_cp": lscp_out,
        "nonexchangeable_cp": nexcp_out,
        "beta_pac_accrual_law": beta_law,
        "beta_pac_cohort_patient_stats": cohort_pat_stats,
        "low_shot_harmonized_curve": lowshot_harm,
        "head11_unified_shift": {
            "wcp_and_zeroshot": h11_wcp,
            "label_shift_cp": h11_lscp,
            "aci_streaming": h11_aci,
            "nonexchangeable_cp": h11_nexcp,
            "low_shot_harmonized_curve": h11_lowshot,
        },
    }


def _eval_epidemiological_audits(df: pd.DataFrame, crc_res: dict[str, Any]) -> dict[str, Any]:
    """MILK10k optical colorimetric proxy audit + Spectrum-shifted 2% primary-care & specialist DCA."""
    in_scope = (df["biopsy_proven"] == True) & (df["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    te = df[(df["split"] == "test") & in_scope].copy()

    # 1. MILK10k optical colorimetric proxy (explicitly non-equivalent to clinician FST!)
    milk_te = te[te["source_dataset"] == "milk10k"].copy()
    milk_cal = df[(df["split"] == "cal") & in_scope & (df["source_dataset"] == "milk10k")].copy()
    milk_tone_audit = {}
    if "milk_tone_inverted" in milk_te.columns:
        # Per-archive MILK10k conformal predictions
        cm = MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=True)
        cm.fit(
            milk_cal["r_rho10_ak1"].to_numpy(float),
            milk_cal["y_native"].to_numpy(int),
            [Modality(str(x)) for x in milk_cal["modality"]],
            [AnatomicalDomain(str(x)) for x in milk_cal["anatomical_domain"]],
            _fst_list(milk_cal),
        )
        for lvl, grp in milk_te.groupby(milk_te["milk_tone_inverted"].fillna(-1).astype(int)):
            if lvl < 0:
                continue
            y = grp["y_native"].to_numpy(int)
            g_p = grp["patient_uid"].astype(str).to_numpy()
            a_bin = float(roc_auc_score(y, grp["p_mal"])) if len(np.unique(y)) == 2 else None
            a_11 = float(roc_auc_score(y, grp["p_mal11_ak1"])) if len(np.unique(y)) == 2 else None
            ci_bin = list(_cluster_boot_ci(y, grp["p_mal"].to_numpy(float), g_p, n_boot=2000, seed=42)) if len(np.unique(y)) == 2 else None
            ci_11 = list(_cluster_boot_ci(y, grp["p_mal11_ak1"].to_numpy(float), g_p, n_boot=2000, seed=42)) if len(np.unique(y)) == 2 else None
            milk_tone_audit[f"tone_{lvl}"] = {
                "n": int(len(grp)),
                "n_mal": int(y.sum()),
                "n_ben": int((y == 0).sum()),
                "binary_auroc": a_bin,
                "binary_ci": ci_bin,
                "head11_auroc": a_11,
                "head11_ci": ci_11,
            }

    # 2. Spectrum-shifted 2% primary-care DCA + Specialist (10%, 20%, 30%) CRC DCA
    crc_ov = crc_res["per_archive_crc_sweep"]["head11_rho10_w10"]["cluster_max"]["overall"]
    base_ov = crc_res["per_archive_crc_sweep"]["binary_base"]["cluster_max"]["overall"]

    def _nb(prev: float, sens: float, spec: float, pt: float) -> float:
        return float(prev * sens - (1.0 - prev) * (1.0 - spec) * (pt / (1.0 - pt)))

    # Break-even benign specificity at 2% prevalence for NB(pt) > 0:
    # 0.02 * sens - 0.98 * (1 - spec) * pt/(1-pt) > 0  =>  spec > 1 - (0.02 * sens * (1-pt)) / (0.98 * pt)
    spec_shift_2pct = {}
    for pt in (0.02, 0.05, 0.10, 0.15, 0.20):
        odds = pt / (1.0 - pt)
        be_spec_base = float(1.0 - (0.02 * base_ov["sens"]) / (0.98 * odds))
        be_spec_crc = float(1.0 - (0.02 * crc_ov["sens"]) / (0.98 * odds))
        ta_nb = float(0.02 - 0.98 * odds)
        sweep_mult = {}
        for m_s in (1.0, 1.5, 2.0, 2.5):
            sp_b = min(0.99, base_ov["spec"] * m_s)
            sp_c = min(0.99, crc_ov["spec"] * m_s)
            sweep_mult[f"mult_{m_s:.1f}x"] = {
                "base_spec_assumed": sp_b,
                "base_nb": _nb(0.02, base_ov["sens"], sp_b, pt),
                "crc_spec_assumed": sp_c,
                "crc_nb": _nb(0.02, crc_ov["sens"], sp_c, pt),
            }
        spec_shift_2pct[f"pt_{int(round(100*pt)):02d}"] = {
            "treat_all_nb": ta_nb,
            "breakeven_spec_base": be_spec_base,
            "breakeven_spec_crc": be_spec_crc,
            "by_benign_spec_multiplier": sweep_mult,
        }

    # 3. Straddling DDI/DDI-2 FST sensitivity (assigning unknown-bin DDI III-IV & DDI-2 3-4 to FST I-III vs IV-VI)
    #    + strictly external Tier-B FST I-III vs IV-VI AUROC
    te_tb = te[te["source_dataset"].isin(TIER_B_DS)].copy()
    is_f13_tb = te_tb["fst_clinician"].isin([1, 2, 3]).to_numpy()
    is_f46_tb = te_tb["fst_clinician"].isin([4, 5, 6]).to_numpy()
    is_straddle_tb = te_tb["source_dataset"].isin(["ddi", "ddi2"]).to_numpy() & te_tb["fst_clinician"].isna().to_numpy()
    ytb = te_tb["y_native"].to_numpy(int)
    ptb_bin = te_tb["p_mal"].to_numpy(float)
    ptb_h11 = te_tb["p_mal11_ak1"].to_numpy(float)

    def _auc_sub(m: np.ndarray) -> dict[str, Any]:
        return {
            "n": int(m.sum()),
            "n_mal": int(ytb[m].sum()),
            "binary_auroc": float(roc_auc_score(ytb[m], ptb_bin[m])),
            "head11_auroc": float(roc_auc_score(ytb[m], ptb_h11[m])),
        }

    straddling_fst_sens = {
        "n_test_straddling_ddi_ddi2": int(is_straddle_tb.sum()),
        "tier_b_strict_fst_i_iii": _auc_sub(is_f13_tb),
        "tier_b_strict_fst_iv_vi": _auc_sub(is_f46_tb),
        "straddling_to_fst_i_iii": {
            "fst_i_iii": _auc_sub(is_f13_tb | is_straddle_tb),
            "fst_iv_vi": _auc_sub(is_f46_tb),
        },
        "straddling_to_fst_iv_vi": {
            "fst_i_iii": _auc_sub(is_f13_tb),
            "fst_iv_vi": _auc_sub(is_f46_tb | is_straddle_tb),
        },
    }

    specialist_dca = {}
    for prev in (0.10, 0.20, 0.30):
        specialist_dca[f"{int(round(100*prev))}pct"] = {}
        for pt in (0.05, 0.10, 0.15, 0.20):
            ta_nb = float(prev - (1.0 - prev) * (pt / (1.0 - pt)))
            specialist_dca[f"{int(round(100*prev))}pct"][f"pt_{int(round(100*pt)):02d}"] = {
                "treat_all_nb": ta_nb,
                "base_cluster_max_nb": _nb(prev, base_ov["sens"], base_ov["spec"], pt),
                "crc_cluster_max_nb": _nb(prev, crc_ov["sens"], crc_ov["spec"], pt),
            }

    return {
        "milk10k_optical_proxy": milk_tone_audit,
        "primary_care_2pct_spectrum_shift_dca": spec_shift_2pct,
        "specialist_dca_cluster_max": specialist_dca,
        "straddling_fst_sensitivity": straddling_fst_sens,
    }


def _eval_abstention_complementarity(df: pd.DataFrame) -> dict[str, Any]:
    """Audit conditional VLM information gain strictly inside encoder conformal abstention set C(x)={0,1} on VLM-500."""
    pool500 = pd.read_parquet(PROCESSED / "vlm500_pool.parquet")
    vpreds = pd.read_parquet(PROCESSED / "vlm500_predictions.parquet")
    in_scope = (df["biopsy_proven"] == True) & (df["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    cal_all = df[(df["split"] == "cal") & in_scope].copy()
    te_idx = df.set_index("lesion_uid").loc[pool500["lesion_uid"].astype(str)].reset_index()

    # Compute per-archive Cluster-Max abstention mask on VLM-500 for BOTH binary & head11 CRC!
    out = {}
    for enc_name, scol, w_mel in [("binary_equal_logit", "p_mal", 1.0), ("head11_crc_rho10_w10", "r_rho10_ak1", 10.0)]:
        # Build per-archive Cluster-Max thresholds
        cal_skeys = [
            build_conformal_stratum_key(Modality(str(r["modality"])), AnatomicalDomain(str(r["anatomical_domain"])), f, True)
            for (_, r), f in zip(cal_all.iterrows(), _fst_list(cal_all))
        ]
        cal_tmp = cal_all.assign(_sk=cal_skeys)
        te_skeys = [
            build_conformal_stratum_key(Modality(str(r["modality"])), AnatomicalDomain(str(r["anatomical_domain"])), f, True)
            for (_, r), f in zip(te_idx.iterrows(), _fst_list(te_idx))
        ]
        abst = np.zeros(len(te_idx), dtype=bool)
        for ds in ALL_DS:
            c_ds = cal_tmp[cal_tmp["source_dataset"] == ds]
            q1m, q0m = {}, {}
            for sk, grp in c_ds.groupby("_sk"):
                mg = grp[grp["y_native"] == 1]
                bg = grp[grp["y_native"] == 0]
                if len(mg):
                    pm = mg.assign(_s=1.0 - mg[scol].to_numpy(float), _mel=(mg["dx_11class"].astype(str) == "mel")).groupby("patient_uid").agg(_s=("_s", "max"), _mel=("_mel", "any"))
                    q1m[str(sk)] = _severity_crc_q1(pm["_s"].to_numpy(float), pm["_mel"].to_numpy(bool), 0.05, w_mel)
                else:
                    q1m[str(sk)] = 1.0
                q0m[str(sk)] = _vovk_q(bg.groupby("patient_uid")[scol].max().to_numpy(float), 0.15) if len(bg) else 1.0
            for i in range(len(te_idx)):
                if te_idx["source_dataset"].iloc[i] != ds:
                    continue
                pv = float(te_idx[scol].iloc[i])
                sk = te_skeys[i]
                in_m = (1.0 - pv) <= q1m.get(sk, 1.0)
                in_b = pv <= q0m.get(sk, 1.0)
                abst[i] = bool((in_m and in_b) or ((not in_m) and (not in_b)))

        sub_y = te_idx.loc[abst, "y_native"].to_numpy(int)
        sub_enc = te_idx.loc[abst, scol].to_numpy(float)
        sub_uids = te_idx.loc[abst, "lesion_uid"].astype(str).tolist()
        enc_auc = float(roc_auc_score(sub_y, sub_enc))
        r_enc = pd.Series(sub_enc).rank(pct=True).to_numpy()
        vlm_in_abst = {}
        for tag in ("qwen2_5_vl_3b_instruct", "qwen2_5_vl_7b", "qwen2_5_vl_32b", "medgemma_4b_it", "medgemma_27b_it"):
            vp = vpreds[vpreds["model_tag"] == tag].set_index("lesion_uid").loc[sub_uids, "p_logprob"].to_numpy(float)
            r_v = pd.Series(vp).rank(pct=True).to_numpy()
            vlm_in_abst[tag] = {
                "vlm_conditional_auroc": float(roc_auc_score(sub_y, vp)),
                "blend_70_30_auroc": float(roc_auc_score(sub_y, 0.7 * r_enc + 0.3 * r_v)),
            }
        out[enc_name] = {
            "n_abstained": int(abst.sum()),
            "n_abstained_mal": int(sub_y.sum()),
            "encoder_conditional_auroc": enc_auc,
            "vlms_in_abstention_zone": vlm_in_abst,
        }
    return out


def main() -> int:
    print("1/5 Extracting frozen head_11class logits across 11,320 clean lesions...", flush=True)
    df, head11_meta = _extract_head11_all()
    print("2/5 Auditing Binary-Head Subspace Collapse & Harmonized AK endpoints...", flush=True)
    subspace = _audit_subspace_collapse(df)
    print("3/5 Running Zero-Split Severity-Weighted CRC & Exact Patient-Cluster Conformal...", flush=True)
    crc_res = _eval_per_archive_crc_and_cluster(df)
    print("4/5 Running Four-Regime Shift Taxonomy (Label-Shift CP, NexCP, Beta-PAC Law)...", flush=True)
    shift_res = _eval_four_regime_shift(df)
    print("5/5 Running MILK10k Colorimetric, Spectrum-Shift DCA & Abstention Complementarity...", flush=True)
    epi_res = _eval_epidemiological_audits(df, crc_res)
    comp_res = _eval_abstention_complementarity(df)

    # Tier-A unbiopsied training accounting (transparent reporting of clinical-diagnosis training rows)
    tr_df = df[df["split"] == "train"].copy()
    unbiop_train = {
        "n_train_total": int(len(tr_df)),
        "n_train_unbiopsied": int((~tr_df["biopsy_proven"].fillna(False).astype(bool)).sum()),
        "pct_train_unbiopsied": float(100.0 * (~tr_df["biopsy_proven"].fillna(False).astype(bool)).mean()),
        "by_dataset": {},
    }
    for ds_t, g_t in tr_df.groupby("source_dataset"):
        nu = int((~g_t["biopsy_proven"].fillna(False).astype(bool)).sum())
        unbiop_train["by_dataset"][str(ds_t)] = {
            "n": int(len(g_t)),
            "n_unbiopsied": nu,
            "pct_unbiopsied": float(100.0 * nu / max(1, len(g_t))),
        }

    # Optional Track 2A Binary-Only LoRA Ablation auto-ingestion
    bin_ablation_out: dict[str, Any] = {"available": False}
    bin_pq = PROCESSED / "natcomm_phase2_outputs" / "binary_only_ablation_predictions.parquet"
    if bin_pq.exists():
        bdf = pd.read_parquet(bin_pq)
        in_scope_m = (df["biopsy_proven"] == True) & (df["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
        te_meta = df[(df["split"] == "test") & in_scope_m].copy()
        te_b = te_meta.merge(bdf[["lesion_uid", "p_bin_eq", "l_mel_probe_eq", "p_mal11_probe_eq"]], on="lesion_uid", how="inner")
        mvb_b = te_b[(te_b["dx_11class"].astype(str) == "mel") | (te_b["y_native"] == 0)].copy()
        mvb_b["y_mel"] = (mvb_b["dx_11class"].astype(str) == "mel").astype(int)
        bin_mvb = {}
        for ck, sub in [
            ("OVERALL", mvb_b),
            ("TIER_A_INTERNAL", mvb_b[mvb_b["source_dataset"].isin(TIER_A_DS)]),
            ("TIER_B_EXTERNAL", mvb_b[mvb_b["source_dataset"].isin(TIER_B_DS)]),
            ("CLINICAL_ONLY", mvb_b[mvb_b["modality"].astype(str).str.upper() == "CLINICAL"]),
            ("FST_I_III", mvb_b[mvb_b["fst_clinician"].isin([1, 2, 3])]),
            ("FST_IV_VI", mvb_b[mvb_b["fst_clinician"].isin([4, 5, 6])]),
            ("ACRAL_GLABROUS", mvb_b[mvb_b["anatomical_domain"].astype(str) == "ACRAL_GLABROUS"]),
        ]:
            ym = sub["y_mel"].to_numpy(int)
            gp = sub["patient_uid"].astype(str).to_numpy()
            sb = sub["p_bin_eq"].to_numpy(float)
            sp = sub["l_mel_probe_eq"].to_numpy(float)
            sh = sub["l_mel_eq"].to_numpy(float)
            bin_mvb[ck] = {
                "n_mel": int(ym.sum()),
                "n_ben": int((ym == 0).sum()),
                "binonly_binhead_auroc": float(roc_auc_score(ym, sb)),
                "binonly_binhead_ci": list(_cluster_boot_ci(ym, sb, gp, n_boot=2000, seed=42)),
                "binonly_probe11_lmel_auroc": float(roc_auc_score(ym, sp)),
                "binonly_probe11_lmel_ci": list(_cluster_boot_ci(ym, sp, gp, n_boot=2000, seed=42)),
                "delta_probe_vs_binhead": float(roc_auc_score(ym, sp) - roc_auc_score(ym, sb)),
                "delong_p": _delong_two_sample_p(ym, sp, sb),
                "cluster_boot_p": _cluster_boot_p(ym, sp, sb, gp, n_boot=2000, seed=42),
                "cotrained_head11_lmel_auroc": float(roc_auc_score(ym, sh)),
                "delta_cotrained_vs_binonly_probe": float(roc_auc_score(ym, sh) - roc_auc_score(ym, sp)),
                "cotrained_vs_probe_delong_p": _delong_two_sample_p(ym, sh, sp),
                "cotrained_vs_probe_boot_p": _cluster_boot_p(ym, sh, sp, gp, n_boot=2000, seed=42),
            }
        # Holm-Bonferroni across all 7 strata for both families
        keys_7 = list(bin_mvb.keys())
        dl_p_h = _holm_adjust({k: bin_mvb[k]["delong_p"] for k in keys_7})
        bt_p_h = _holm_adjust({k: bin_mvb[k]["cluster_boot_p"] for k in keys_7})
        dl_c_h = _holm_adjust({k: bin_mvb[k]["cotrained_vs_probe_delong_p"] for k in keys_7})
        bt_c_h = _holm_adjust({k: bin_mvb[k]["cotrained_vs_probe_boot_p"] for k in keys_7})
        for k in keys_7:
            bin_mvb[k]["delong_holm_p"] = float(dl_p_h[k])
            bin_mvb[k]["cluster_boot_holm_p"] = float(bt_p_h[k])
            bin_mvb[k]["cotrained_vs_probe_delong_holm_p"] = float(dl_c_h[k])
            bin_mvb[k]["cotrained_vs_probe_boot_holm_p"] = float(bt_c_h[k])
        bin_ablation_out = {
            "available": True,
            "n_test_matched": int(len(te_b)),
            "overall_malignancy_binhead_auroc": float(roc_auc_score(te_b["y_native"], te_b["p_bin_eq"])),
            "overall_malignancy_probe11_auroc": float(roc_auc_score(te_b["y_native"], te_b["p_mal11_probe_eq"])),
            "tier_a_malignancy_binhead_auroc": float(roc_auc_score(te_b.loc[te_b["source_dataset"].isin(TIER_A_DS), "y_native"], te_b.loc[te_b["source_dataset"].isin(TIER_A_DS), "p_bin_eq"])),
            "tier_b_malignancy_binhead_auroc": float(roc_auc_score(te_b.loc[te_b["source_dataset"].isin(TIER_B_DS), "y_native"], te_b.loc[te_b["source_dataset"].isin(TIER_B_DS), "p_bin_eq"])),
            "tier_b_malignancy_probe11_auroc": float(roc_auc_score(te_b.loc[te_b["source_dataset"].isin(TIER_B_DS), "y_native"], te_b.loc[te_b["source_dataset"].isin(TIER_B_DS), "p_mal11_probe_eq"])),
            "fst_iv_vi_malignancy_binhead_auroc": float(roc_auc_score(te_b.loc[te_b["fst_clinician"].isin([4, 5, 6]), "y_native"], te_b.loc[te_b["fst_clinician"].isin([4, 5, 6]), "p_bin_eq"])),
            "acral_malignancy_binhead_auroc": float(roc_auc_score(te_b.loc[te_b["anatomical_domain"].astype(str) == "ACRAL_GLABROUS", "y_native"], te_b.loc[te_b["anatomical_domain"].astype(str) == "ACRAL_GLABROUS", "p_bin_eq"])),
            "melanoma_vs_benign": bin_mvb,
        }

    payload = {
        "head11_meta": head11_meta,
        "unbiopsied_train_accounting": unbiop_train,
        "subspace_collapse": subspace,
        "binary_only_ablation": bin_ablation_out,
        "severity_crc_and_patient_cluster": crc_res,
        "four_regime_shift": shift_res,
        "epidemiological_audits": epi_res,
        "abstention_complementarity_baseline": comp_res,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Also merge cleanly into paper_stats_verified.json under natcomm_phase1
    pstats = json.loads((PROCESSED / "paper_stats_verified.json").read_text(encoding="utf-8"))
    pstats["natcomm_phase1"] = payload
    (PROCESSED / "paper_stats_verified.json").write_text(json.dumps(pstats, indent=2), encoding="utf-8")

    print("\n=== PHASE 1 HEADLINE SUMMARY ===")
    print("Head-11 repro max abs err:", head11_meta["repro_max_abs_err_p_mal"])
    print("Melanoma-vs-Benign AUROC (binary -> head11 l_mel):")
    for ck, v in subspace["melanoma_vs_benign"].items():
        print(f"  {ck:16s}: {v['binary_p_mal_auroc']:.4f} -> {v['head11_l_mel_auroc']:.4f} (Δ={v['delta_auroc']:+.4f}, boot Holm P={v['cluster_boot_holm_p']:.4f})")
    print("Macro-7archive AUROC (native / AK=1 / AK=0):")
    for ep in ("native", "harmonized_ak1", "harmonized_ak0_invasive"):
        m7 = subspace["endpoints"][ep]["macro_7archive"]
        ov = subspace["endpoints"][ep]["cohorts"]["OVERALL"]
        print(f"  {ep:24s}: macro7 {m7['binary_p_mal']:.4f}->{m7['head11_sum']:.4f}/{m7['head11_r_rho3']:.4f} | overall {ov['binary_p_mal']:.4f}->{ov['head11_sum']:.4f}/{ov['head11_r_rho3']:.4f}")
    print("Zero-Split Per-Archive Severity CRC (Cluster-Max):")
    for k in ("binary_base", "head11_rho1_w1", "head11_rho3_w5", "head11_rho10_w10"):
        r = crc_res["per_archive_crc_sweep"][k]["cluster_max"]
        print(f"  {k:18s}: sens={100*r['overall']['sens']:.2f}% spec={100*r['overall']['spec']:.2f}% | mel={100*r['melanoma']['all_sens']:.2f}% (FN={r['melanoma']['all_fn']}) TB_mel={100*r['melanoma']['tier_b_sens']:.2f}%")
    print("Label-Shift CP (Podkopaev & Ramdas):")
    for tn, v in shift_res["label_shift_cp"]["targets"].items():
        print(f"  {tn:14s}: pi {v['pi_true']:.3f} vs MLLS {v['pi_mlls_est']:.3f} | Brier {v['raw_brier']:.4f}->{v['mlls_brier']:.4f} | marg cov={100*v['marginal_lscp_coverage']:.2f}% sens={100*v['marginal_lscp_sens']:.2f}% mel={100*(v['marginal_lscp_mel_sens'] or 0):.1f}%")
    print("Abstention Complementarity (head11_crc_rho10_w10):")
    c11 = comp_res["head11_crc_rho10_w10"]
    print(f"  n_abst={c11['n_abstained']} (mal={c11['n_abstained_mal']}) | enc={c11['encoder_conditional_auroc']:.4f} | VLMs=" + ", ".join(f"{k}:{v['vlm_conditional_auroc']:.3f}" for k, v in c11["vlms_in_abstention_zone"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
