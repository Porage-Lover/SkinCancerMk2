from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from backend.core.schemas import (
    AnatomicalDomain,
    Modality,
    TIER_B_LODO_DATASETS,
    TriageAction,
    derive_fst_stratum,
)
from backend.services.conformal_referral import MondrianConformalCalibrator
from scripts.compute_final_submission_audits import paired_delong_test
from scripts.compute_paper_stats import _ci_pair, _cluster_bootstrap_indices, compute_ece

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PAPER_STATS_PATH = PROCESSED_DIR / "paper_stats_verified.json"
CLIN_SPEC_PATH = PROCESSED_DIR / "preds_clinical_specialist_tta.parquet"
ENSEMBLE_OUT_PATH = PROCESSED_DIR / "predictions_ensemble.parquet"


def _safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6))


def _fit_temperature_1d(logits: np.ndarray, y: np.ndarray) -> float:
    def _nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        p = np.clip(expit(logits / t), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize(_nll, x0=[0.0], method="BFGS")
    return float(np.clip(np.exp(res.x[0]), 0.1, 10.0))


def _calibration_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    lp = _safe_logit(p_c)

    def _nll_slope(params: np.ndarray) -> float:
        a, b = params
        z = a + b * lp
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    res_s = minimize(_nll_slope, x0=[0.0, 1.0], method="BFGS")
    slope = float(res_s.x[1])

    def _nll_citl(a_arr: np.ndarray) -> float:
        z = a_arr[0] + lp
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    res_c = minimize(_nll_citl, x0=[0.0], method="BFGS")
    citl = float(res_c.x[0])
    oe = float(np.sum(y) / max(1e-9, float(np.sum(p_c))))
    return {
        "slope": slope,
        "citl": citl,
        "oe_ratio": oe,
        "brier": float(brier_score_loss(y, p_c)),
        "ece": float(compute_ece(y, p_c, n_bins=10)),
    }


def _eval_conformal_df(
    cal_df: pd.DataFrame, eval_df: pd.DataFrame, p_col: str, fst_derm: bool
) -> dict[str, Any]:
    cal = MondrianConformalCalibrator(
        alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=fst_derm
    )
    fsts_c = [derive_fst_stratum(int(v) if pd.notna(v) else None) for v in cal_df["fst_clinician"]]
    cal.fit(
        p_mal=cal_df[p_col].to_numpy(dtype=np.float64),
        y_mal=cal_df["malignancy_binary"].to_numpy(dtype=np.int64),
        modalities=[Modality(str(m)) for m in cal_df["modality"]],
        anatomical_domains=[AnatomicalDomain(str(d)) for d in cal_df["anatomical_domain"]],
        fst_strata=fsts_c,
    )
    tb = cal_df[cal_df["source_dataset"].astype(str).str.lower().isin(TIER_B_LODO_DATASETS)]
    if not tb.empty and fst_derm:
        tb_fsts = [derive_fst_stratum(int(v) if pd.notna(v) else None) for v in tb["fst_clinician"]]
        cal.fit_cross_conformal_cv_plus(
            p_mal=tb[p_col].to_numpy(dtype=np.float64),
            y_mal=tb["malignancy_binary"].to_numpy(dtype=np.int64),
            patient_uids=tb["patient_uid"].astype(str).tolist(),
            modalities=[Modality(str(m)) for m in tb["modality"]],
            anatomical_domains=[AnatomicalDomain(str(d)) for d in tb["anatomical_domain"]],
            fst_strata=tb_fsts,
            only_underpowered_below=19,
        )
    tp = fn = tn = fp = abst = 0
    for r in eval_df.itertuples(index=False):
        fst = derive_fst_stratum(int(r.fst_clinician) if pd.notna(r.fst_clinician) else None)
        res = cal.predict(
            p_mal=float(getattr(r, p_col)),
            modality=Modality(str(r.modality)),
            anatomical_domain=AnatomicalDomain(str(r.anatomical_domain)),
            fst_stratum=fst,
        )
        y = int(r.malignancy_binary)
        referred = res.triage_action != TriageAction.LOW_RISK_MONITOR
        if res.triage_action == TriageAction.CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL:
            abst += 1
        if y == 1:
            tp += int(referred)
            fn += int(not referred)
        else:
            fp += int(referred)
            tn += int(not referred)
    n = int(len(eval_df))
    return {
        "n": n,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "abstention_count": abst,
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else None,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "abstention_rate": float(abst / n) if n else None,
        "referral_burden": float((tp + fp) / n) if n else None,
    }


def main() -> int:
    d_fm = pd.read_parquet(PROCESSED_DIR / "predictions_dermfm_zero.parquet").sort_values("lesion_uid").reset_index(drop=True)
    d_lp = pd.read_parquet(PROCESSED_DIR / "predictions_dermlip_panderm.parquet").sort_values("lesion_uid").reset_index(drop=True)
    d_dn = pd.read_parquet(PROCESSED_DIR / "predictions_dinov2_vitb14.parquet").sort_values("lesion_uid").reset_index(drop=True)

    assert (d_fm["lesion_uid"].astype(str).to_numpy() == d_lp["lesion_uid"].astype(str).to_numpy()).all()
    assert (d_fm["lesion_uid"].astype(str).to_numpy() == d_dn["lesion_uid"].astype(str).to_numpy()).all()

    base = d_fm.copy()
    base["p_fm"] = d_fm["p_mal"].to_numpy(dtype=np.float64)
    base["p_lp"] = d_lp["p_mal"].to_numpy(dtype=np.float64)
    base["p_dn"] = d_dn["p_mal"].to_numpy(dtype=np.float64)
    base["l_fm"] = _safe_logit(base["p_fm"].to_numpy())
    base["l_lp"] = _safe_logit(base["p_lp"].to_numpy())
    base["l_dn"] = _safe_logit(base["p_dn"].to_numpy())
    base["fst_stratum"] = [
        derive_fst_stratum(int(v) if pd.notna(v) else None).value for v in base["fst_clinician"]
    ]

    # Optionally integrate Colab Phase 2.2 clinical-view specialist TTA predictions
    has_clin_spec = CLIN_SPEC_PATH.exists()
    if has_clin_spec:
        cs = pd.read_parquet(CLIN_SPEC_PATH)
        print(f"Detected Colab clinical specialist file: {CLIN_SPEC_PATH.name} ({len(cs)} rows)", flush=True)
        # Support either p_mal_clin_spec_tta or p_mal column
        cs_col = "p_mal_clin_spec_tta" if "p_mal_clin_spec_tta" in cs.columns else "p_mal"
        cs_map = dict(zip(cs["lesion_uid"].astype(str), cs[cs_col].to_numpy(dtype=np.float64)))
        base["p_clin_spec"] = [cs_map.get(str(u), np.nan) for u in base["lesion_uid"]]
        base["has_clin_spec"] = base["p_clin_spec"].notna()
    else:
        print("No preds_clinical_specialist_tta.parquet yet — running 3-backbone local ensemble.", flush=True)

    # STRICT Tier-A internal in-scope biopsy-proven val split only (880 total -> 877 in-scope -> 749 biopsy-proven!)
    val_mask = (
        (base["split"] == "val")
        & (base["biopsy_proven"] == True)  # noqa: E712
        & (base["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
        & (~base["source_dataset"].str.lower().isin(TIER_B_LODO_DATASETS))
    )
    val_df = base[val_mask].copy()
    y_val = val_df["malignancy_binary"].to_numpy(dtype=np.int64)
    X_val = val_df[["l_fm", "l_lp", "l_dn"]].to_numpy(dtype=np.float64)
    X_all = base[["l_fm", "l_lp", "l_dn"]].to_numpy(dtype=np.float64)

    # 1. Equal-weight logit average + val temperature scaling
    raw_eq_val = np.mean(X_val, axis=1)
    t_eq = _fit_temperature_1d(raw_eq_val, y_val)
    base["p_equal_logit_avg"] = expit(np.mean(X_all, axis=1) / t_eq)

    # 2. Val-fitted L2 logistic stacking
    lr_stack = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
    lr_stack.fit(X_val, y_val)
    base["p_val_logistic_stack"] = lr_stack.predict_proba(X_all)[:, 1]
    stack_weights = {
        "dermfm_zero": float(lr_stack.coef_[0, 0]),
        "dermlip_panderm": float(lr_stack.coef_[0, 1]),
        "dinov2_vitb14": float(lr_stack.coef_[0, 2]),
        "intercept": float(lr_stack.intercept_[0]),
    }

    # 3. Empirical-CDF rank average (referenced strictly to val distribution) + val Platt
    def _val_ref_cdf(ref: np.ndarray, vals: np.ndarray) -> np.ndarray:
        sref = np.sort(ref)
        return np.clip(np.searchsorted(sref, vals, side="right") / max(1, len(sref)), 1e-4, 1.0 - 1e-4)

    r_val = np.mean(
        np.vstack([_val_ref_cdf(val_df[c].to_numpy(), val_df[c].to_numpy()) for c in ("p_fm", "p_lp", "p_dn")]),
        axis=0,
    )
    r_all = np.mean(
        np.vstack([_val_ref_cdf(val_df[c].to_numpy(), base[c].to_numpy()) for c in ("p_fm", "p_lp", "p_dn")]),
        axis=0,
    )
    lr_rank = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    lr_rank.fit(_safe_logit(r_val)[:, None], y_val)
    base["p_rank_avg_stack"] = lr_rank.predict_proba(_safe_logit(r_all)[:, None])[:, 1]

    combiners = ["equal_logit_avg", "val_logistic_stack", "rank_avg_stack"]

    # 4. Optional clinical-specialist blend (fit strictly on internal val clinical-only/clinical-bearing rows)
    if has_clin_spec:
        v_cs = base[val_mask & base["has_clin_spec"]].copy()
        if len(v_cs) >= 40:
            X_vcs = np.column_stack([_safe_logit(v_cs["p_equal_logit_avg"].to_numpy()), _safe_logit(v_cs["p_clin_spec"].to_numpy())])
            lr_cs = LogisticRegression(C=0.5, max_iter=500, random_state=42)
            lr_cs.fit(X_vcs, v_cs["malignancy_binary"].to_numpy(dtype=np.int64))
            p_blend = base["p_equal_logit_avg"].to_numpy(dtype=np.float64).copy()
            cs_idx = base.index[base["has_clin_spec"] & (base["modality"] == Modality.CLINICAL.value)]
            if len(cs_idx) > 0:
                X_tcs = np.column_stack([
                    _safe_logit(base.loc[cs_idx, "p_equal_logit_avg"].to_numpy()),
                    _safe_logit(base.loc[cs_idx, "p_clin_spec"].to_numpy()),
                ])
                p_blend[cs_idx] = lr_cs.predict_proba(X_tcs)[:, 1]
            base["p_clin_spec_blend"] = p_blend
            combiners.append("clin_spec_blend")

    # Select best combiner strictly by internal val AUROC
    val_aurocs = {
        name: float(roc_auc_score(y_val, base.loc[val_mask, f"p_{name}"].to_numpy()))
        for name in combiners
    }
    best_name = max(val_aurocs, key=val_aurocs.get)
    print(f"Internal val AUROCs (n={len(val_df)}): " + ", ".join(f"{k}={v:.4f}" for k, v in val_aurocs.items()), flush=True)
    print(f"Selected combiner (by internal val only): {best_name} | stack weights={stack_weights}", flush=True)

    # Evaluate all combiners + standalone DermFM-Zero on held-out N=2,238
    bp = base[
        (base["biopsy_proven"] == True)  # noqa: E712
        & (base["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
    ].copy()
    test_df = bp[bp["split"] == "test"].reset_index(drop=True)
    cal_full = bp[bp["split"] == "cal"].reset_index(drop=True)
    cal_tier_a = cal_full[~cal_full["source_dataset"].str.lower().isin(TIER_B_LODO_DATASETS)].reset_index(drop=True)

    def _eval_model(p_col: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for ck, sub in [
            ("OVERALL", test_df),
            ("TIER_A_INTERNAL", test_df[~test_df["source_dataset"].str.lower().isin(TIER_B_LODO_DATASETS)]),
            ("TIER_B_EXTERNAL", test_df[test_df["source_dataset"].str.lower().isin(TIER_B_LODO_DATASETS)]),
            ("FST_I_III", test_df[test_df["fst_stratum"] == "FST_I_III"]),
            ("FST_IV_VI", test_df[test_df["fst_stratum"] == "FST_IV_VI"]),
            ("ACRAL_GLABROUS", test_df[test_df["anatomical_domain"] == "ACRAL_GLABROUS"]),
        ]:
            y = sub["malignancy_binary"].to_numpy(dtype=np.int64)
            p = sub[p_col].to_numpy(dtype=np.float64)
            pfm = sub["p_fm"].to_numpy(dtype=np.float64)
            pids = sub["patient_uid"].astype(str).to_numpy()
            auroc = float(roc_auc_score(y, p))
            auprc = float(average_precision_score(y, p))
            b_roc, b_prc, b_diff = [], [], []
            for idx in _cluster_bootstrap_indices(pids, 1000, seed=42):
                if len(np.unique(y[idx])) == 2:
                    a1 = float(roc_auc_score(y[idx], p[idx]))
                    b_roc.append(a1)
                    b_prc.append(float(average_precision_score(y[idx], p[idx])))
                    b_diff.append(a1 - float(roc_auc_score(y[idx], pfm[idx])))
            d_arr = np.asarray(b_diff, dtype=np.float64)
            dl = paired_delong_test(y, p, pfm) if p_col != "p_fm" else {"delta_auroc": 0.0, "delong_p_value": 1.0, "p_value": 1.0}
            p_boot = float(min(1.0, 2.0 * min(np.mean(d_arr <= 0.0), np.mean(d_arr >= 0.0)))) if p_col != "p_fm" else 1.0

            sub_eval_tier_b = sub[sub["source_dataset"].str.lower().isin(TIER_B_LODO_DATASETS)] if ck == "FST_IV_VI" else sub
            cf_50 = _eval_conformal_df(cal_full, sub, p_col, fst_derm=True)
            cf_zs = _eval_conformal_df(cal_tier_a, sub_eval_tier_b, p_col, fst_derm=False)
            out[ck] = {
                "n": int(len(sub)),
                "n_mal": int(np.sum(y == 1)),
                "n_ben": int(np.sum(y == 0)),
                "auroc": auroc,
                "auroc_ci_low": _ci_pair(b_roc)["ci_low"],
                "auroc_ci_high": _ci_pair(b_roc)["ci_high"],
                "auprc": auprc,
                "auprc_ci_low": _ci_pair(b_prc)["ci_low"],
                "auprc_ci_high": _ci_pair(b_prc)["ci_high"],
                "delta_auroc_vs_dermfm": float(auroc - float(roc_auc_score(y, pfm))),
                "delong_p_vs_dermfm": float(dl["p_value"]),
                "bootstrap_p_vs_dermfm": p_boot,
                "calibration": _calibration_metrics(y, p),
                "conformal_50pct_site_cal": cf_50,
                "conformal_zero_shot_tier_a": cf_zs,
            }
        return out

    results_all = {"standalone_dermfm_zero": _eval_model("p_fm")}
    for name in combiners:
        results_all[name] = _eval_model(f"p_{name}")

    print("\n=== Held-out N=2,238 Ensemble Results ===", flush=True)
    for k, res in results_all.items():
        ov, fs, ac = res["OVERALL"], res["FST_IV_VI"], res["ACRAL_GLABROUS"]
        print(
            f"  {k:24s} | OVR AUC={ov['auroc']:.4f} (P={ov['delong_p_vs_dermfm']:.4f}) spec={100*ov['conformal_50pct_site_cal']['specificity']:.2f}% | "
            f"FST AUC={fs['auroc']:.4f} (P={fs['delong_p_vs_dermfm']:.4f}) spec={100*fs['conformal_50pct_site_cal']['specificity']:.2f}% | "
            f"ACR AUC={ac['auroc']:.4f} spec={100*ac['conformal_50pct_site_cal']['specificity']:.2f}%",
            flush=True,
        )

    # Export predictions_ensemble.parquet using the internal-val-selected combiner
    out_df = d_fm.copy()
    out_df["p_mal"] = base[f"p_{best_name}"].to_numpy(dtype=np.float64)
    out_df["ensemble_method"] = best_name
    out_df["p_mal_dermfm_zero"] = base["p_fm"].to_numpy(dtype=np.float64)
    out_df["p_mal_dermlip_panderm"] = base["p_lp"].to_numpy(dtype=np.float64)
    out_df["p_mal_dinov2_vitb14"] = base["p_dn"].to_numpy(dtype=np.float64)
    out_df.to_parquet(ENSEMBLE_OUT_PATH, index=False)
    print(f"Saved {ENSEMBLE_OUT_PATH.name} (selected={best_name})", flush=True)

    # Compute prevalence-adjusted DCA (conformal + Bayes continuous) for BOTH selected Ensemble and standalone DermFM-Zero
    def _bayes_dca(cal_b: pd.DataFrame, eval_b: pd.DataFrame, p_col: str) -> dict[str, Any]:
        y_e = eval_b["malignancy_binary"].to_numpy(dtype=np.int64)
        p_e = np.clip(eval_b[p_col].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
        raw_prev = float(np.mean(y_e))
        cf_res = _eval_conformal_df(cal_b, eval_b, p_col, fst_derm=True)
        se_cf = float(cf_res["sensitivity"])
        sp_cf = float(cf_res["specificity"])
        grid = np.round(np.arange(0.02, 0.21, 0.01), 2)
        prev_out: dict[str, Any] = {}
        for prev_label, prev in [("2pct", 0.02), ("5pct", 0.05), ("10pct", 0.10), ("20pct", 0.20), ("raw_52pct", raw_prev)]:
            log_shift = float(logit(np.clip(prev, 1e-5, 1 - 1e-5)) - logit(np.clip(raw_prev, 1e-5, 1 - 1e-5)))
            p_adj = expit(logit(p_e) + log_shift)
            nb_cf, nb_b, nb_all, keys_d = [], [], [], {}
            for pt in grid:
                w = pt / (1.0 - pt)
                n_cf = se_cf * prev - (1.0 - sp_cf) * (1.0 - prev) * w
                # Bayes-adjusted continuous risk thresholding at pt using test TPR/FPR scaled to prevalence
                pred_pos = p_adj >= pt
                tpr = float(np.mean(pred_pos[y_e == 1]))
                fpr = float(np.mean(pred_pos[y_e == 0]))
                n_by = tpr * prev - fpr * (1.0 - prev) * w
                n_al = prev - (1.0 - prev) * w
                nb_cf.append(float(n_cf)); nb_b.append(float(n_by)); nb_all.append(float(n_al))
                if pt in (0.05, 0.10, 0.15, 0.20):
                    keys_d[f"{pt:.2f}"] = {"conformal": float(n_cf), "bayes_continuous": float(n_by), "treat_all": float(n_al)}
            prev_out[prev_label] = {
                "prevalence": float(prev),
                "thresholds": [float(x) for x in grid],
                "conformal_nb": nb_cf,
                "bayes_nb": nb_b,
                "treat_all_nb": nb_all,
                "key_thresholds": keys_d,
            }
        return {"raw_prevalence": raw_prev, "conformal_sens": se_cf, "conformal_spec": sp_cf, "prevalences": prev_out}

    ens_dca = _bayes_dca(cal_full, test_df, f"p_{best_name}")
    dz_dca = _bayes_dca(cal_full, test_df, "p_fm")

    stats = json.loads(PAPER_STATS_PATH.read_text(encoding="utf-8"))
    stats["multi_backbone_ensemble"] = {
        "has_clinical_specialist_tta": bool(has_clin_spec),
        "val_n": int(len(val_df)),
        "val_accounting": {"raw_val": 880, "in_scope_val": 877, "in_scope_biopsy_val": int(len(val_df))},
        "val_aurocs": val_aurocs,
        "selected_combiner": best_name,
        "equal_logit_temperature": float(t_eq),
        "logistic_stack_weights": stack_weights,
        "methods": results_all,
        "prevalence_adjusted_dca_ensemble": ens_dca,
        "prevalence_adjusted_dca_dermfm_zero": dz_dca,
    }
    PAPER_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved multi_backbone_ensemble to {PAPER_STATS_PATH.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
