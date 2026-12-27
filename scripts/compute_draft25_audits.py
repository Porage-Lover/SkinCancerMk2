from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import binom
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from backend.core.schemas import (
    AnatomicalDomain,
    Modality,
    build_conformal_stratum_key,
    derive_fst_stratum,
)
from backend.services.conformal_referral import MondrianConformalCalibrator
from backend.services.shift_conformal import weighted_conformal_quantile
from scripts.compute_v2_option_a_stats import (
    _cal_metrics,
    _cluster_boot_p,
    _delong_two_sample_p,
    _fst_list,
    _holm_adjust,
    _vovk_q,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
STATS_PATH = PROCESSED / "paper_stats_verified.json"


def _eval_lowdim_wcp(
    src_df: pd.DataFrame,
    tgt_df: pd.DataFrame,
    feat_mode: str,
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.15,
    c_reg: float = 0.5,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Low-dimensional WCP domain classifier (PCA-16 or 3-logit score-space + 3 modality indicators)."""
    mods = ["PAIRED", "DERMOSCOPIC", "CLINICAL"]

    def _mod_oh(df: pd.DataFrame) -> np.ndarray:
        m = df["modality"].astype(str).str.upper().to_numpy()
        return np.column_stack([(m == k).astype(np.float64) for k in mods])

    if feat_mode == "pca16":
        z_src = np.vstack(src_df["z_joint"].to_list()).astype(np.float64)
        z_tgt = np.vstack(tgt_df["z_joint"].to_list()).astype(np.float64)
        z_all = np.vstack([z_src, z_tgt])
        m_all = np.vstack([_mod_oh(src_df), _mod_oh(tgt_df)])
        n_feat_out = 16 + m_all.shape[1]
    elif feat_mode == "logits3":
        cols = ["raw_z_dermfm", "raw_z_dermlip", "raw_z_dinov2"]
        X_all = np.vstack([
            np.hstack([src_df[cols].to_numpy(float), _mod_oh(src_df)]),
            np.hstack([tgt_df[cols].to_numpy(float), _mod_oh(tgt_df)]),
        ])
        n_feat_out = int(X_all.shape[1])
    elif feat_mode == "logits3_nomod":
        cols = ["raw_z_dermfm", "raw_z_dermlip", "raw_z_dinov2"]
        X_all = np.vstack([src_df[cols].to_numpy(float), tgt_df[cols].to_numpy(float)])
        n_feat_out = int(X_all.shape[1])
    else:
        raise ValueError(feat_mode)

    n_all = len(src_df) + len(tgt_df)
    y_dom = np.concatenate([np.zeros(len(src_df), dtype=int), np.ones(len(tgt_df), dtype=int)])
    g_all = np.concatenate([
        ("src::" + src_df["patient_uid"].astype(str)).to_numpy(),
        ("tgt::" + tgt_df["patient_uid"].astype(str)).to_numpy(),
    ])
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    p_dom = np.zeros(n_all, dtype=np.float64)
    for tr, va in skf.split(np.zeros(n_all), y_dom, g_all):
        if feat_mode == "pca16":
            sc_z = StandardScaler().fit(z_all[tr])
            pca = PCA(n_components=16, random_state=seed).fit(sc_z.transform(z_all[tr]))
            x_tr = np.hstack([pca.transform(sc_z.transform(z_all[tr])), m_all[tr]])
            x_va = np.hstack([pca.transform(sc_z.transform(z_all[va])), m_all[va]])
        else:
            x_tr = X_all[tr]
            x_va = X_all[va]
        sc = StandardScaler().fit(x_tr)
        clf = LogisticRegression(C=c_reg, max_iter=1000, random_state=seed).fit(sc.transform(x_tr), y_dom[tr])
        p_dom[va] = clf.predict_proba(sc.transform(x_va))[:, 1]

    dom_auroc = float(roc_auc_score(y_dom, p_dom))
    p_dom_c = np.clip(p_dom, 1e-4, 1.0 - 1e-4)
    ratio = float(len(src_df)) / float(len(tgt_df))
    w_all = ratio * (p_dom_c / (1.0 - p_dom_c))
    lo, hi = np.percentile(w_all, [1.0, 99.0])
    w_all = np.clip(w_all, lo, hi)
    w_src = w_all[: len(src_df)]
    w_tgt = w_all[len(src_df) :]

    ess_all = float((np.sum(w_src) ** 2) / max(1e-12, np.sum(w_src ** 2)))
    ess_ratio = float(ess_all / len(w_src))
    p_inf_all = w_tgt / (float(w_src.sum()) + w_tgt)

    # Exact stratum-malignant WCP quantiles (matching shift_conformal.py: fst_stratified_dermoscopy_enabled=False)
    def _skeys(df: pd.DataFrame) -> list[str]:
        fsts = _fst_list(df)
        return [
            build_conformal_stratum_key(
                Modality(str(r["modality"])),
                AnatomicalDomain(str(r["anatomical_domain"])),
                fst,
                fst_stratified_dermoscopy_enabled=False,
            )
            for (_, r), fst in zip(df.iterrows(), fsts)
        ]

    src_strata = _skeys(src_df)
    tgt_strata = _skeys(tgt_df)
    src_y = src_df["malignancy_binary"].to_numpy(int)
    src_p = src_df["p_mal"].to_numpy(float)
    tgt_y = tgt_df["malignancy_binary"].to_numpy(int)
    tgt_p = tgt_df["p_mal"].to_numpy(float)

    # Group source scores & weights by stratum + class
    st_mal_s: dict[str, list[float]] = {}
    st_mal_w: dict[str, list[float]] = {}
    st_ben_s: dict[str, list[float]] = {}
    st_ben_w: dict[str, list[float]] = {}
    for sk, yv, pv, wv in zip(src_strata, src_y, src_p, w_src):
        if yv == 1:
            st_mal_s.setdefault(sk, []).append(1.0 - pv)
            st_mal_w.setdefault(sk, []).append(wv)
        else:
            st_ben_s.setdefault(sk, []).append(pv)
            st_ben_w.setdefault(sk, []).append(wv)

    # Fallback pool by (modality, domain) without FST when stratum empty
    md_mal_s: dict[str, list[float]] = {}
    md_mal_w: dict[str, list[float]] = {}
    md_ben_s: dict[str, list[float]] = {}
    md_ben_w: dict[str, list[float]] = {}
    for mod, dom, yv, pv, wv in zip(src_df["modality"], src_df["anatomical_domain"], src_y, src_p, w_src):
        mk = f"{str(mod).upper()}|{str(dom).upper()}"
        if yv == 1:
            md_mal_s.setdefault(mk, []).append(1.0 - pv)
            md_mal_w.setdefault(mk, []).append(wv)
        else:
            md_ben_s.setdefault(mk, []).append(pv)
            md_ben_w.setdefault(mk, []).append(wv)

    p_inf_mal_list, clamped, disch, abst = [], [], [], []
    for i, (sk, pv, wt) in enumerate(zip(tgt_strata, tgt_p, w_tgt)):
        mk = f"{str(tgt_df['modality'].iloc[i]).upper()}|{str(tgt_df['anatomical_domain'].iloc[i]).upper()}"
        ms = st_mal_s.get(sk) or md_mal_s.get(mk) or list(1.0 - src_p[src_y == 1])
        mw = st_mal_w.get(sk) or md_mal_w.get(mk) or list(w_src[src_y == 1])
        bs = st_ben_s.get(sk) or md_ben_s.get(mk) or list(src_p[src_y == 0])
        bw = st_ben_w.get(sk) or md_ben_w.get(mk) or list(w_src[src_y == 0])
        mw_arr = np.asarray(mw, float)
        bw_arr = np.asarray(bw, float)
        p_inf_m = float(wt / (float(mw_arr.sum()) + wt))
        p_inf_mal_list.append(p_inf_m)
        q1 = weighted_conformal_quantile(np.asarray(ms, float), mw_arr, float(wt), alpha_fn)
        q0 = weighted_conformal_quantile(np.asarray(bs, float), bw_arr, float(wt), alpha_fp)
        clamped.append(q1 >= 1.0 - 1e-12)
        in_m = (1.0 - pv) <= q1
        in_b = pv <= q0
        disch.append(bool(in_b and not in_m))
        abst.append(bool((in_b and in_m) or (not in_b and not in_m)))

    disch_a = np.asarray(disch, bool)
    abst_a = np.asarray(abst, bool)
    fn = int(((tgt_y == 1) & disch_a).sum())
    tn = int(((tgt_y == 0) & disch_a).sum())
    nm = int((tgt_y == 1).sum())
    nb = int((tgt_y == 0).sum())
    return {
        "n_features": n_feat_out,
        "domain_auroc": dom_auroc,
        "ess_source_all": ess_all,
        "ess_ratio_all": ess_ratio,
        "median_p_inf_all": float(np.median(p_inf_all)),
        "median_p_inf_mal": float(np.median(p_inf_mal_list)),
        "clamped_frac": float(np.mean(clamped)),
        "sensitivity": float(1.0 - fn / max(1, nm)),
        "specificity": float(tn / max(1, nb)),
        "abstention_rate": float(abst_a.mean()),
    }


def main() -> int:
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    oa = stats["option_a_v2_stats"]
    eps = 1e-6

    # --- 1. Dual-view paired-139 2,000-resample patient-cluster bootstrap Holm P (m=2) + Nested-48 exact matched scores ---
    pool500 = pd.read_parquet(PROCESSED / "vlm500_pool.parquet")
    vpreds = pd.read_parquet(PROCESSED / "vlm500_predictions.parquet")
    dv_df = pd.read_parquet(PROCESSED / "vlm500_paired139_dualview_bf16.parquet")
    sv_eq_df = pd.read_parquet(PROCESSED / "vlm500_equal_logit_single_view.parquet").set_index("lesion_uid")
    eq_df = pd.read_parquet(PROCESSED / "predictions_equal_logit_m749.parquet").set_index("lesion_uid")

    dv_p139_boot_raw: dict[str, float] = {}
    dv_p139_delong_raw: dict[str, float] = {}
    dv_nested48_matched: dict[str, Any] = {}
    mp120 = json.loads((ROOT / "data/study_cache/master_pool.json").read_text(encoding="utf-8"))
    uids120 = {str(c["lesion_uid"]) for c in mp120}

    for tag in ("qwen2_5_vl_7b", "medgemma_4b_it"):
        sub_sv = vpreds[vpreds["model_tag"] == tag][["lesion_uid", "p_logprob"]].rename(columns={"p_logprob": "sv_lp"})
        sub_dv = dv_df[dv_df["model_tag"] == f"{tag}_dualview"][["lesion_uid", "p_logprob"]].rename(columns={"p_logprob": "dv_lp"})
        j = pool500.merge(sub_sv, on="lesion_uid", how="inner").merge(sub_dv, on="lesion_uid", how="inner")
        yj = j["malignancy_binary"].to_numpy(int)
        gj = j["patient_uid"].astype(str).to_numpy()
        dv_p139_delong_raw[tag] = _delong_two_sample_p(yj, j["dv_lp"].to_numpy(float), j["sv_lp"].to_numpy(float))
        dv_p139_boot_raw[tag] = _cluster_boot_p(yj, j["dv_lp"].to_numpy(float), j["sv_lp"].to_numpy(float), gj, n_boot=2000, seed=42)

        j48 = j[j["lesion_uid"].astype(str).isin(uids120)]
        y48 = j48["malignancy_binary"].to_numpy(int)
        dv_nested48_matched[tag] = {
            "n": int(len(j48)),
            "single_view_auroc": float(roc_auc_score(y48, j48["sv_lp"])),
            "dual_view_auroc": float(roc_auc_score(y48, j48["dv_lp"])),
        }

    dv_p139_delong_holm = _holm_adjust(dv_p139_delong_raw)
    dv_p139_boot_holm = _holm_adjust(dv_p139_boot_raw)
    dualview_boot_audit = {
        "delong_raw_p": dv_p139_delong_raw,
        "delong_holm_p": dv_p139_delong_holm,
        "cluster_boot_raw_p": dv_p139_boot_raw,
        "cluster_boot_holm_p": dv_p139_boot_holm,
        "nested_48_matched": dv_nested48_matched,
        "paired_139_equal_logit_dual": float(oa["vlm500_single_view_equal_logit_sensitivity"]["PAIRED_139"]["dual_view_auroc"]),
        "paired_139_equal_logit_single": float(oa["vlm500_single_view_equal_logit_sensitivity"]["PAIRED_139"]["single_view_auroc"]),
    }

    # --- 2. 5-Fold OOF Temperature-Scaled & Platt-Scaled VLM Brier & ECE on VLM-500 ---
    y500 = pool500["malignancy_binary"].to_numpy(int)
    g500 = pool500["patient_uid"].astype(str).to_numpy()
    skf5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    vlm_oof_cal: dict[str, Any] = {}
    for tag in ("qwen2_5_vl_3b_instruct", "qwen2_5_vl_7b", "qwen2_5_vl_32b", "medgemma_4b_it", "medgemma_27b_it"):
        sub_v = vpreds[vpreds["model_tag"] == tag].set_index("lesion_uid").loc[pool500["lesion_uid"]]
        z_raw = (sub_v["logp_yes"].to_numpy(float) - sub_v["logp_no"].to_numpy(float))
        p_raw = sub_v["p_logprob"].to_numpy(float)
        oof_t = np.zeros(len(y500), dtype=float)
        oof_platt = np.zeros(len(y500), dtype=float)
        for tr, va in skf5.split(z_raw, y500, g500):
            z_tr, y_tr = z_raw[tr], y500[tr]

            def _nll_t(T: float) -> float:
                q = np.clip(expit(z_tr / T), 1e-7, 1 - 1e-7)
                return float(-np.mean(y_tr * np.log(q) + (1 - y_tr) * np.log(1 - q)))

            t_opt = float(minimize_scalar(_nll_t, bounds=(0.1, 30.0), method="bounded").x)
            oof_t[va] = expit(z_raw[va] / t_opt)

            def _nll_ab(ab: np.ndarray) -> float:
                q = np.clip(expit(np.clip(ab[0] + ab[1] * z_tr, -30.0, 30.0)), 1e-7, 1 - 1e-7)
                return float(-np.mean(y_tr * np.log(q) + (1 - y_tr) * np.log(1 - q)))

            ab_opt = minimize(_nll_ab, np.array([0.0, 1.0]), method="BFGS").x
            oof_platt[va] = expit(np.clip(ab_opt[0] + ab_opt[1] * z_raw[va], -30.0, 30.0))

        raw_m = _cal_metrics(y500, p_raw)
        t_m = _cal_metrics(y500, oof_t)
        pl_m = _cal_metrics(y500, oof_platt)
        vlm_oof_cal[tag] = {
            "raw_brier": raw_m["brier"],
            "raw_ece": raw_m["ece"],
            "oof_temp_brier": t_m["brier"],
            "oof_temp_ece": t_m["ece"],
            "oof_platt_brier": pl_m["brier"],
            "oof_platt_ece": pl_m["ece"],
        }

    # --- 3. Low-Dimensional WCP Sensitivity Audit (PCA-16 + 3-Logit Score-Space) ---
    p_fm = pd.read_parquet(PROCESSED / "predictions_dermfm_zero.parquet")
    p_dl = pd.read_parquet(PROCESSED / "predictions_dermlip_panderm.parquet")
    p_di = pd.read_parquet(PROCESSED / "predictions_dinov2_vitb14.parquet")
    ckpt_t0 = {
        bk: float(torch.load(ROOT / f"data/weights/v2_{bk}.pt", map_location="cpu", weights_only=False)["temperature"])
        for bk in ("dermfm_zero", "dermlip_panderm", "dinov2_vitb14")
    }
    full_eq = pd.read_parquet(PROCESSED / "predictions_equal_logit_m749.parquet").copy()
    for bk, pdf, colname in [("dermfm_zero", p_fm, "raw_z_dermfm"), ("dermlip_panderm", p_dl, "raw_z_dermlip"), ("dinov2_vitb14", p_di, "raw_z_dinov2")]:
        mp_z = dict(zip(pdf["lesion_uid"].astype(str), logit(np.clip(pdf["p_mal"].to_numpy(float), eps, 1 - eps)) * ckpt_t0[bk]))
        full_eq[colname] = [mp_z[str(u)] for u in full_eq["lesion_uid"]]

    in_scope_w = (full_eq["biopsy_proven"] == True) & (full_eq["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    tier_a_ds = ["milk10k", "bald", "derm7pt", "pad_ufes_20"]
    tier_b_ds = ["mra_midas", "ddi", "ddi2"]
    src_ta = full_eq[(full_eq["split"] == "cal") & in_scope_w & full_eq["source_dataset"].isin(tier_a_ds)].copy()
    tgt_ta_test = full_eq[(full_eq["split"] == "test") & in_scope_w & full_eq["source_dataset"].isin(tier_a_ds)].copy()
    tb_all = full_eq[full_eq["split"].isin(["cal", "test"]) & in_scope_w & full_eq["source_dataset"].isin(tier_b_ds)].copy()

    lowdim_wcp: dict[str, dict[str, Any]] = {"pca16": {}, "logits3": {}, "logits3_clinical_only": {}}
    targets_w = {
        "TIER_A_TEST": tgt_ta_test,
        "MRA_MIDAS": tb_all[tb_all["source_dataset"] == "mra_midas"].copy(),
        "TIER_B_POOLED": tb_all.copy(),
        "DDI": tb_all[tb_all["source_dataset"] == "ddi"].copy(),
        "DDI2": tb_all[tb_all["source_dataset"] == "ddi2"].copy(),
        "FST_IV_VI": tb_all[tb_all["fst_clinician"].isin([4, 5, 6])].copy(),
    }
    for fmode in ("pca16", "logits3"):
        for tname, tdf in targets_w.items():
            lowdim_wcp[fmode][tname] = _eval_lowdim_wcp(src_ta, tdf, feat_mode=fmode)

    # Within-modality clinical-only 3-logit WCP (PAD-UFES-20 cal n=156 -> DDI & DDI-2; removes modality-pooling confound)
    src_clin = src_ta[src_ta["modality"].astype(str).str.upper() == "CLINICAL"].copy()
    lowdim_wcp["logits3_clinical_only"]["source_summary"] = {
        "n_total": int(len(src_clin)),
        "n_mal": int((src_clin["malignancy_binary"] == 1).sum()),
        "n_ben": int((src_clin["malignancy_binary"] == 0).sum()),
        "fst_i_iii_mal": int(((src_clin["fst_clinician"].isin([1, 2, 3])) & (src_clin["malignancy_binary"] == 1)).sum()),
        "fst_i_iii_ben": int(((src_clin["fst_clinician"].isin([1, 2, 3])) & (src_clin["malignancy_binary"] == 0)).sum()),
        "fst_iv_vi_mal": int(((src_clin["fst_clinician"].isin([4, 5, 6])) & (src_clin["malignancy_binary"] == 1)).sum()),
        "fst_iv_vi_ben": int(((src_clin["fst_clinician"].isin([4, 5, 6])) & (src_clin["malignancy_binary"] == 0)).sum()),
    }
    for tname in ("DDI", "DDI2"):
        lowdim_wcp["logits3_clinical_only"][tname] = _eval_lowdim_wcp(src_clin, targets_w[tname], feat_mode="logits3_nomod")

    # --- 4. Harmonized Section 2.3 Safeguards (Matched 749-row T*=0.7699 + Strict Single-Archive BALD n_cal_mal=21!) ---
    t0_fm = ckpt_t0["dermfm_zero"]
    t749_fm = float(oa["matched_749_val_temperature"]["dermfm_zero"]["t_matched_749"])
    abl_df = pd.read_parquet(PROCESSED / "ablation_missing_metadata.parquet").copy()
    for src_col, dst_col in [("p_mal_unmasked", "p_mal_unmasked_m749"), ("p_mal_masked", "p_mal_masked_m749")]:
        z_raw = logit(np.clip(abl_df[src_col].to_numpy(float), eps, 1 - eps)) * t0_fm
        abl_df[dst_col] = expit(z_raw / t749_fm)
    abl_df.to_parquet(PROCESSED / "ablation_missing_metadata.parquet", index=False)

    mm_m749: dict[str, Any] = {}
    for ds in ("ddi", "ddi2"):
        sub = abl_df[abl_df["source_dataset"] == ds]
        sub_m = sub[sub["malignancy_binary"] == 1]
        mm_m749[ds] = {
            "unmasked_all_median": float(np.median(sub["p_mal_unmasked_m749"])),
            "masked_all_median": float(np.median(sub["p_mal_masked_m749"])),
            "unmasked_mal_median": float(np.median(sub_m["p_mal_unmasked_m749"])),
            "masked_mal_median": float(np.median(sub_m["p_mal_masked_m749"])),
            "unmasked_auroc": float(roc_auc_score(sub["malignancy_binary"], sub["p_mal_unmasked_m749"])),
            "masked_auroc": float(roc_auc_score(sub["malignancy_binary"], sub["p_mal_masked_m749"])),
        }
    fst46_abl = abl_df[abl_df["fst_stratum"].astype(str) == "FST_IV_VI"]
    mm_m749["fst_iv_vi_pooled"] = {
        "n": int(len(fst46_abl)),
        "unmasked_auroc": float(roc_auc_score(fst46_abl["malignancy_binary"], fst46_abl["p_mal_unmasked_m749"])),
        "masked_auroc": float(roc_auc_score(fst46_abl["malignancy_binary"], fst46_abl["p_mal_masked_m749"])),
    }

    # Strict single-archive BALD S_(k) vs S_(k+1) (n_cal_mal = 21, ZERO MRA-MIDAS pooling!) under BOTH DermFM-Zero m749 AND Equal-Logit!
    bald_cal_fm = p_fm[(p_fm["split"] == "cal") & (p_fm["source_dataset"] == "bald") & (p_fm["biopsy_proven"] == True)].copy()  # noqa: E712
    bald_te_fm = p_fm[(p_fm["split"] == "test") & (p_fm["source_dataset"] == "bald") & (p_fm["biopsy_proven"] == True)].copy()  # noqa: E712
    bald_cal_fm["p_m749"] = expit((logit(np.clip(bald_cal_fm["p_mal"].to_numpy(float), eps, 1 - eps)) * t0_fm) / t749_fm)
    bald_te_fm["p_m749"] = expit((logit(np.clip(bald_te_fm["p_mal"].to_numpy(float), eps, 1 - eps)) * t0_fm) / t749_fm)
    bald_cal_eq = full_eq[(full_eq["split"] == "cal") & (full_eq["source_dataset"] == "bald") & (full_eq["biopsy_proven"] == True)].copy()  # noqa: E712
    bald_te_eq = full_eq[(full_eq["split"] == "test") & (full_eq["source_dataset"] == "bald") & (full_eq["biopsy_proven"] == True)].copy()  # noqa: E712

    def _bald_order_stat(c_df: pd.DataFrame, t_df: pd.DataFrame, col: str) -> dict[str, Any]:
        s_mal = np.sort(1.0 - c_df.loc[c_df["malignancy_binary"] == 1, col].to_numpy(float))
        s_ben = np.sort(c_df.loc[c_df["malignancy_binary"] == 0, col].to_numpy(float))
        n_m, n_b = len(s_mal), len(s_ben)
        yt = t_df["malignancy_binary"].to_numpy(int)
        pt = t_df[col].to_numpy(float)
        out: dict[str, Any] = {"n_cal_mal": n_m, "n_cal_ben": n_b, "sweep": {}}
        for a in (0.05, 0.10, 0.15):
            k_ex = int(np.ceil((n_m + 1) * (1.0 - a)))
            q1_ex = 1.0 if k_ex > n_m else float(s_mal[k_ex - 1])
            q1_sh = 1.0 if (k_ex + 1) > n_m else float(s_mal[k_ex])
            kb = int(np.ceil((n_b + 1) * (1.0 - 0.15)))
            q0 = 1.0 if kb > n_b else float(s_ben[kb - 1])
            row_a: dict[str, Any] = {}
            for lbl, q1 in [("exact_Sk", q1_ex), ("shifted_Sk1", q1_sh)]:
                in_m = (1.0 - pt) <= q1
                in_b = pt <= q0
                disch = in_b & (~in_m)
                row_a[lbl] = {
                    "q1": q1,
                    "sensitivity": float(1.0 - ((yt == 1) & disch).sum() / (yt == 1).sum()),
                    "specificity": float(((yt == 0) & disch).sum() / (yt == 0).sum()),
                }
            out["sweep"][f"{a:.2f}"] = row_a
        return out

    bald_single_archive = {
        "dermfm_zero_m749": _bald_order_stat(bald_cal_fm, bald_te_fm, "p_m749"),
        "equal_logit_primary": _bald_order_stat(bald_cal_eq, bald_te_eq, "p_mal"),
    }

    # --- 5. Exact FST IV-VI per-archive clamping breakdown + DDI binomial tail ---
    cal_in = full_eq[(full_eq["split"] == "cal") & in_scope_w].copy()
    test_in = full_eq[(full_eq["split"] == "test") & in_scope_w].copy()
    fst46_by_archive: dict[str, Any] = {}
    for ds in ("pad_ufes_20", "mra_midas", "ddi", "ddi2"):
        csub = cal_in[cal_in["source_dataset"] == ds]
        tsub = test_in[(test_in["source_dataset"] == ds) & (test_in["fst_clinician"].isin([4, 5, 6]))]
        cm_ds = MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=True)
        cm_ds.fit(
            csub["p_mal"].to_numpy(float),
            csub["malignancy_binary"].to_numpy(int),
            [Modality(str(x)) for x in csub["modality"]],
            [AnatomicalDomain(str(x)) for x in csub["anatomical_domain"]],
            _fst_list(csub),
        )
        c_f46 = csub[csub["fst_clinician"].isin([4, 5, 6])]
        disch_t = []
        q1s = []
        for (_, r), fst in zip(tsub.iterrows(), _fst_list(tsub)):
            res = cm_ds.predict(float(r["p_mal"]), Modality(str(r["modality"])), AnatomicalDomain(str(r["anatomical_domain"])), fst)
            q1s.append(res.q_hat_malignant)
            disch_t.append(res.prediction_set == ["benign"])
        disch_a = np.asarray(disch_t, bool)
        yt = tsub["malignancy_binary"].to_numpy(int)
        fst46_by_archive[ds] = {
            "n_cal_fst46_mal": int((c_f46["malignancy_binary"] == 1).sum()),
            "n_test_fst46": int(len(tsub)),
            "n_test_fst46_ben": int((yt == 0).sum()),
            "tn": int(((yt == 0) & disch_a).sum()),
            "specificity": float(((yt == 0) & disch_a).sum() / max(1, (yt == 0).sum())),
            "min_q1": float(min(q1s)) if q1s else None,
            "all_clamped": bool(all(q >= 1.0 - 1e-12 for q in q1s)) if q1s else None,
        }

    ddi_binom_p = float(1.0 - binom.cdf(7, 86, 0.05))

    # --- 6. Draft 26 Exact Verifications (Cal histology, Equal-Logit CITLs on 2,261 streams, DermFM AK=1 Tier-B) ---
    cal_mal_df = cal_in[cal_in["malignancy_binary"] == 1]
    cal_dx = cal_mal_df["dx_11class"].fillna("UNMAPPED").astype(str).value_counts().to_dict()
    te_mal_df = test_in[test_in["malignancy_binary"] == 1]
    te_dx = te_mal_df["dx_11class"].fillna("UNMAPPED").astype(str).value_counts().to_dict()

    eq_stream_citl = {}
    for sname, sdf in [
        ("MRA_MIDAS", tb_all[tb_all["source_dataset"] == "mra_midas"]),
        ("DDI", tb_all[tb_all["source_dataset"] == "ddi"]),
        ("DDI2", tb_all[tb_all["source_dataset"] == "ddi2"]),
        ("TIER_B_POOLED", tb_all),
        ("FST_IV_VI", tb_all[tb_all["fst_clinician"].isin([4, 5, 6])]),
    ]:
        eq_stream_citl[sname] = float(_cal_metrics(sdf["malignancy_binary"].to_numpy(int), sdf["p_mal"].to_numpy(float))["citl"])

    # DermFM-Zero AK=1 Tier-B External (n=1,139) AUROC for Suppl Table 2c
    tb_te_fm = p_fm[(p_fm["split"] == "test") & (p_fm["biopsy_proven"] == True) & (p_fm["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL") & p_fm["source_dataset"].isin(tier_b_ds)].copy()  # noqa: E712
    tb_te_fm["p_m749"] = expit((logit(np.clip(tb_te_fm["p_mal"].to_numpy(float), eps, 1 - eps)) * t0_fm) / t749_fm)
    y_tb_ak1 = ((tb_te_fm["malignancy_binary"] == 1) | (tb_te_fm["dx_11class"].astype(str) == "akiec")).astype(int).to_numpy()
    dermfm_tb_ak1_auroc = float(roc_auc_score(y_tb_ak1, tb_te_fm["p_m749"].to_numpy(float)))

    draft26_ver = {
        "cal_malignant_total": int(len(cal_mal_df)),
        "cal_malignant_dx11": {k: int(v) for k, v in cal_dx.items()},
        "test_malignant_total": int(len(te_mal_df)),
        "test_malignant_dx11": {k: int(v) for k, v in te_dx.items()},
        "equal_logit_tier_b_caltest_citl": eq_stream_citl,
        "dermfm_tier_b_ak1_auroc": dermfm_tb_ak1_auroc,
        "acral_eq_vs_dermfm_boot_holm_p": float(oa["equal_logit_vs_dermfm_cluster_boot_holm_p"]["ACRAL_GLABROUS"]),
    }

    oa["draft25_audits"] = {
        "dualview_paired139_boot_and_nested48": dualview_boot_audit,
        "vlm500_oof_temp_and_platt_cal": vlm_oof_cal,
        "lowdim_wcp_sensitivity": lowdim_wcp,
        "missing_metadata_m749": mm_m749,
        "bald_single_archive_order_stat": bald_single_archive,
        "fst_iv_vi_per_archive_clamping": fst46_by_archive,
        "ddi_per_archive_fn_binom_p": ddi_binom_p,
        "draft26_verifications": draft26_ver,
    }
    stats["option_a_v2_stats"] = oa
    STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("=== 3. LOW-DIM WCP SENSITIVITY (IN-FOLD PCA-16, 3-LOGIT, CLINICAL-ONLY 3-LOGIT) ===")
    print(json.dumps(lowdim_wcp, indent=2))
    print("=== 6. DRAFT 26 VERIFICATIONS ===")
    print(json.dumps(draft26_ver, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
