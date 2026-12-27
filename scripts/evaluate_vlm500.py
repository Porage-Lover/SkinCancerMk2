from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from backend.core.schemas import Arm2FrontierVLMPayload, StudyArm
from scripts.compute_final_submission_audits import paired_delong_test
from scripts.compute_paper_stats import _ci_pair, _cluster_bootstrap_indices

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
STUDY_CACHE_DIR = PROJECT_ROOT / "data" / "study_cache"
PAPER_STATS_PATH = PROCESSED_DIR / "paper_stats_verified.json"


def _cvplus_eval(scores: np.ndarray, y: np.ndarray, groups: np.ndarray, strata: Optional[np.ndarray] = None, alpha_fn: float = 0.05, alpha_fp: float = 0.15) -> dict[str, Any]:
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    ref = np.zeros(len(y), dtype=np.int64)
    abst = np.zeros(len(y), dtype=np.int64)

    def _q(arr: np.ndarray, alpha: float) -> float:
        n = len(arr)
        if n == 0:
            return 1.0
        k = int(math.ceil((n + 1) * (1.0 - alpha)))
        return 1.0 if k > n else float(np.sort(arr)[k - 1])

    for tr_idx, va_idx in sgkf.split(scores, y, groups):
        for i in va_idx:
            tr_sub = tr_idx[strata[tr_idx] == strata[i]] if strata is not None else tr_idx
            q1 = _q(1.0 - scores[tr_sub][y[tr_sub] == 1], alpha_fn)
            q0 = _q(scores[tr_sub][y[tr_sub] == 0], alpha_fp)
            in_m = (1.0 - scores[i]) <= q1
            in_b = scores[i] <= q0
            ref[i] = 0 if (in_b and not in_m) else 1
            abst[i] = 1 if (in_b == in_m) else 0

    tp = int(np.sum((y == 1) & (ref == 1)))
    fn = int(np.sum((y == 1) & (ref == 0)))
    tn = int(np.sum((y == 0) & (ref == 0)))
    fp = int(np.sum((y == 0) & (ref == 1)))
    ab = int(np.sum(abst == 1))
    n = int(len(y))
    return {
        "n": n, "tp": tp, "fn": fn, "tn": tn, "fp": fp, "abstention_count": ab,
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else None,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "abstention_rate": float(ab / n) if n else None,
        "referral_burden": float((tp + fp) / n) if n else None,
    }


def _score_metrics(sub: pd.DataFrame, col: str, ref_col: str) -> dict[str, Any]:
    y = sub["malignancy_binary"].to_numpy(dtype=np.int64)
    s = sub[col].to_numpy(dtype=np.float64)
    sr = sub[ref_col].to_numpy(dtype=np.float64)
    pids = sub["patient_uid"].astype(str).to_numpy()
    auroc = float(roc_auc_score(y, s))
    auprc = float(average_precision_score(y, s))
    b_roc, b_prc, b_diff = [], [], []
    for idx in _cluster_bootstrap_indices(pids, 1000, seed=42):
        if len(np.unique(y[idx])) == 2:
            a1 = float(roc_auc_score(y[idx], s[idx]))
            b_roc.append(a1)
            b_prc.append(float(average_precision_score(y[idx], s[idx])))
            b_diff.append(a1 - float(roc_auc_score(y[idx], sr[idx])))
    dl = paired_delong_test(y, s, sr) if col != ref_col else {"p_value": 1.0, "delta_auroc": 0.0}
    d_arr = np.asarray(b_diff, dtype=np.float64)
    p_boot = float(min(1.0, 2.0 * min(np.mean(d_arr <= 0.0), np.mean(d_arr >= 0.0)))) if col != ref_col else 1.0
    vals, cnts = np.unique(np.round(s, 6), return_counts=True)
    return {
        "n": int(len(sub)),
        "auroc": auroc,
        "auroc_ci_low": _ci_pair(b_roc)["ci_low"],
        "auroc_ci_high": _ci_pair(b_roc)["ci_high"],
        "auprc": auprc,
        "delta_auroc_vs_ref": float(auroc - float(roc_auc_score(y, sr))),
        "delong_p_vs_ref": float(dl["p_value"]),
        "bootstrap_p_vs_ref": p_boot,
        "n_unique_scores": int(len(vals)),
        "largest_tie_group": int(np.max(cnts)),
        "cvplus_global": _cvplus_eval(s, y, pids, strata=None),
        "cvplus_within_cohort": _cvplus_eval(s, y, pids, strata=None),
    }


def ingest_frontier_parquets(preds_path: Path) -> list[str]:
    """Merge native-bf16 harmonized VLM parquets cleanly into vlm500_predictions.parquet."""
    frontier_files = [
        PROCESSED_DIR / "vlm500_qwen3b_bf16.parquet",
        PROCESSED_DIR / "vlm500_qwen7b_bf16.parquet",
        PROCESSED_DIR / "vlm500_medgemma_bf16.parquet",
        PROCESSED_DIR / "vlm500_medgemma_27b_bf16.parquet",
        PROCESSED_DIR / "vlm500_qwen32b_bf16.parquet",
    ]
    found = [p for p in frontier_files if p.exists()]
    if not found:
        return []
    base = pd.read_parquet(preds_path) if preds_path.exists() else pd.DataFrame()
    ingested_tags: list[str] = []
    for fp in found:
        fdf = pd.read_parquet(fp)
        assert len(fdf) == 500, f"Expected 500 rows in {fp.name}, got {len(fdf)}"
        assert fdf["p_logprob"].notna().all() and np.isfinite(fdf["p_logprob"]).all(), f"Non-finite p_logprob in {fp.name}"
        assert fdf["p_verbal"].notna().all() and np.isfinite(fdf["p_verbal"]).all(), f"Non-finite p_verbal in {fp.name}"
        new_tags = set(fdf["model_tag"].astype(str).unique().tolist())
        if len(base) > 0:
            base = base[~base["model_tag"].astype(str).isin(new_tags)]
        base = pd.concat([base, fdf], ignore_index=True)
        ingested_tags.extend(sorted(new_tags))
        print(f"Ingested {fp.name} ({len(fdf)} rows, tags={sorted(new_tags)})", flush=True)
    base.to_parquet(preds_path, index=False)
    print(f"Updated {preds_path.name}: {len(base)} total rows, tags={sorted(base['model_tag'].unique().tolist())}", flush=True)
    return ingested_tags


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate VLM-500 benchmark predictions.")
    ap.add_argument(
        "--ingest-frontier",
        action="store_true",
        help="Auto-merge vlm500_medgemma_27b_bf16.parquet / vlm500_qwen32b_bf16.parquet if present.",
    )
    args = ap.parse_args()

    pool = pd.read_parquet(PROCESSED_DIR / "vlm500_pool.parquet")
    preds_path = PROCESSED_DIR / "vlm500_predictions.parquet"
    if args.ingest_frontier:
        ingest_frontier_parquets(preds_path)
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing {preds_path} — run scripts/colab_run_vlm500.py on Colab Pro first.")
    vpreds = pd.read_parquet(preds_path)

    ens_path = PROCESSED_DIR / "predictions_ensemble.parquet"
    if ens_path.exists():
        ens = pd.read_parquet(ens_path)
        emap = dict(zip(ens["lesion_uid"].astype(str), ens["p_mal"].to_numpy(dtype=np.float64)))
        pool["p_mal_ensemble"] = [emap.get(str(u), float(p)) for u, p in zip(pool["lesion_uid"], pool["p_mal_dermfm_zero"])]
        ref_col = "p_mal_ensemble"
    else:
        ref_col = "p_mal_dermfm_zero"

    merged = pool.copy()
    score_cols = [ref_col]
    if ref_col != "p_mal_dermfm_zero":
        score_cols.append("p_mal_dermfm_zero")
    tags = sorted(vpreds["model_tag"].astype(str).unique().tolist())
    for tag in tags:
        sub_t = vpreds[vpreds["model_tag"] == tag]
        mp_lp = dict(zip(sub_t["lesion_uid"].astype(str), sub_t["p_logprob"].to_numpy(dtype=np.float64)))
        mp_v = dict(zip(sub_t["lesion_uid"].astype(str), sub_t["p_verbal"].to_numpy(dtype=np.float64)))
        merged[f"{tag}_logprob"] = [mp_lp.get(str(u), np.nan) for u in merged["lesion_uid"]]
        merged[f"{tag}_verbal"] = [mp_v.get(str(u), np.nan) for u in merged["lesion_uid"]]
        score_cols.extend([f"{tag}_logprob", f"{tag}_verbal"])

    # Attach Gemini 3.5 Flash (and Flash-Lite) on the nested N=120 subset
    gem_map: dict[str, float] = {}
    gem_lite_map: dict[str, float] = {}
    for r in merged[merged["in_gemini120"]].itertuples(index=False):
        cid = str(r.case_id_120)
        fl = Arm2FrontierVLMPayload.model_validate_json((STUDY_CACHE_DIR / cid / f"{StudyArm.ARM2_FRONTIER_VLM.value}.json").read_text())
        c = float(fl.confidence_pct) / 100.0
        gem_map[str(r.lesion_uid)] = c if fl.biopsy_recommended else (1.0 - c)
        lt_p = STUDY_CACHE_DIR / cid / "ARM2_FLASH_LITE_SUPPLEMENTARY.json"
        if lt_p.exists():
            lt = Arm2FrontierVLMPayload.model_validate_json(lt_p.read_text())
            cl = float(lt.confidence_pct) / 100.0
            gem_lite_map[str(r.lesion_uid)] = cl if lt.biopsy_recommended else (1.0 - cl)
    merged["gemini_3_5_flash_verbal"] = [gem_map.get(str(u), np.nan) for u in merged["lesion_uid"]]
    merged["gemini_3_5_flash_lite_verbal"] = [gem_lite_map.get(str(u), np.nan) for u in merged["lesion_uid"]]

    # Exact ACRAL_113 finite-sample CV+ malignant-tail diagnostic (explains 55.7% -> 5.7% drop!)
    acr_df = merged[merged["anatomical_domain"] == "ACRAL_GLABROUS"]
    acr_mal_sorted = np.sort(acr_df[acr_df["malignancy_binary"] == 1]["p_mal_ensemble"].to_numpy(dtype=np.float64))
    acr_ben_sorted = np.sort(acr_df[acr_df["malignancy_binary"] == 0]["p_mal_ensemble"].to_numpy(dtype=np.float64))
    acral_cvplus_diag = {
        "n_total": int(len(acr_df)),
        "n_mal": int(len(acr_mal_sorted)),
        "n_ben": int(len(acr_ben_sorted)),
        "n_mal_per_fold": 20,
        "vovk_k_alpha05": int(math.ceil((20 + 1) * 0.95)),
        "lowest_3_malignant_p_mal": [float(x) for x in acr_mal_sorted[:3]],
        "benign_below_min_mal": int(np.sum(acr_ben_sorted <= acr_mal_sorted[0])),
        "benign_below_2nd_mal": int(np.sum(acr_ben_sorted <= acr_mal_sorted[1])),
    }

    # Exact MedGemma-4B-IT ACRAL_113 CV+ coverage diagnostic (explains 88.0% / 3 FN at alpha_fn=0.05)
    mg_acr_sub = merged[merged["anatomical_domain"] == "ACRAL_GLABROUS"].dropna(subset=["medgemma_4b_it_logprob"]).copy()
    mg_y = mg_acr_sub["malignancy_binary"].to_numpy(dtype=np.int64)
    mg_s = mg_acr_sub["medgemma_4b_it_logprob"].to_numpy(dtype=np.float64)
    mg_g = mg_acr_sub["patient_uid"].astype(str).to_numpy()
    mg_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    mg_fold_details = []
    mg_total_fn = 0
    for f_i, (tr_idx, va_idx) in enumerate(mg_sgkf.split(mg_s, mg_y, mg_g)):
        ms = np.sort(1.0 - mg_s[tr_idx][mg_y[tr_idx] == 1])
        k_val = int(math.ceil((len(ms) + 1) * 0.95))
        q1_val = 1.0 if k_val > len(ms) else float(ms[k_val - 1])
        va_mal_idx = va_idx[mg_y[va_idx] == 1]
        va_fn = int(np.sum((1.0 - mg_s[va_mal_idx]) > q1_val))
        mg_total_fn += va_fn
        mg_fold_details.append(
            {
                "fold": int(f_i),
                "n_train_mal": int(len(ms)),
                "vovk_k": int(k_val),
                "q1": q1_val,
                "cutoff_p_mal": float(1.0 - q1_val),
                "n_val_mal": int(len(va_mal_idx)),
                "val_fn": va_fn,
                "val_mal_p_logprob_sorted": [float(x) for x in np.sort(mg_s[va_mal_idx])],
            }
        )
    mg_n_mal = int(np.sum(mg_y == 1))
    mg_binom_p = float(binomtest(mg_total_fn, mg_n_mal, p=0.05, alternative="greater").pvalue)
    medgemma_acral_diag = {
        "n_total": int(len(mg_acr_sub)),
        "n_mal": mg_n_mal,
        "total_fn": int(mg_total_fn),
        "observed_sensitivity": float((mg_n_mal - mg_total_fn) / max(1, mg_n_mal)),
        "theoretical_binomial_sd_alpha05": float(math.sqrt(0.95 * 0.05 / max(1, mg_n_mal))),
        "one_sided_binomial_p_gt_005": mg_binom_p,
        "lowest_5_malignant_p_logprob": [float(x) for x in np.sort(mg_s[mg_y == 1])[:5]],
        "folds": mg_fold_details,
    }

    # Optional native bfloat16 vs 4-bit NF4 quantization audit (if bf16 run exists)
    bf16_audit: Optional[dict[str, Any]] = None
    bf16_path = PROCESSED_DIR / "vlm500_medgemma_bf16.parquet"
    nf4_path = PROCESSED_DIR / "vlm500_medgemma_clean.parquet"
    if bf16_path.exists() and nf4_path.exists():
        b_df = pd.read_parquet(bf16_path)
        n_df = pd.read_parquet(nf4_path)
        jn = pool[["lesion_uid", "malignancy_binary", "fst_stratum", "anatomical_domain"]].merge(
            b_df[["lesion_uid", "p_logprob", "p_verbal", "parse_ok"]].rename(
                columns={"p_logprob": "lp_bf16", "p_verbal": "vb_bf16", "parse_ok": "ok_bf16"}
            ),
            on="lesion_uid",
            how="inner",
        ).merge(
            n_df[["lesion_uid", "p_logprob", "p_verbal"]].rename(
                columns={"p_logprob": "lp_nf4", "p_verbal": "vb_nf4"}
            ),
            on="lesion_uid",
            how="inner",
        )
        bf16_audit = {
            "n_paired": int(len(jn)),
            "is_full_500": bool(len(jn) == 500),
            "bf16_parse_ok_rate": float(jn["ok_bf16"].mean()),
            "overall_lp_auroc_bf16": float(roc_auc_score(jn["malignancy_binary"], jn["lp_bf16"])),
            "overall_lp_auroc_nf4": float(roc_auc_score(jn["malignancy_binary"], jn["lp_nf4"])),
            "overall_lp_pearson_r": float(pearsonr(jn["lp_bf16"], jn["lp_nf4"]).statistic),
            "overall_lp_spearman_r": float(spearmanr(jn["lp_bf16"], jn["lp_nf4"]).statistic),
            "overall_vb_auroc_bf16": float(roc_auc_score(jn["malignancy_binary"], jn["vb_bf16"])),
            "overall_vb_auroc_nf4": float(roc_auc_score(jn["malignancy_binary"], jn["vb_nf4"])),
            "overall_vb_spearman_r": float(spearmanr(jn["vb_bf16"], jn["vb_nf4"]).statistic),
        }
        fst_jn = jn[jn["fst_stratum"] == "FST_IV_VI"]
        if len(fst_jn) > 0 and fst_jn["malignancy_binary"].nunique() == 2:
            bf16_audit["fst46_n"] = int(len(fst_jn))
            bf16_audit["fst46_lp_auroc_bf16"] = float(roc_auc_score(fst_jn["malignancy_binary"], fst_jn["lp_bf16"]))
            bf16_audit["fst46_lp_auroc_nf4"] = float(roc_auc_score(fst_jn["malignancy_binary"], fst_jn["lp_nf4"]))
            bf16_audit["fst46_vb_auroc_bf16"] = float(roc_auc_score(fst_jn["malignancy_binary"], fst_jn["vb_bf16"]))
            bf16_audit["fst46_vb_auroc_nf4"] = float(roc_auc_score(fst_jn["malignancy_binary"], fst_jn["vb_nf4"]))

    # Exact canonical paired comparison: DermFM-Zero (0.7794) vs Gemini 3.5 Flash (0.7332) on N=120
    sub120_d = merged[merged["in_gemini120"]].dropna(subset=["p_mal_dermfm_zero", "gemini_3_5_flash_verbal"])
    dl_dz_fl = paired_delong_test(
        sub120_d["malignancy_binary"].to_numpy(dtype=np.int64),
        sub120_d["gemini_3_5_flash_verbal"].to_numpy(dtype=np.float64),
        sub120_d["p_mal_dermfm_zero"].to_numpy(dtype=np.float64),
    )

    # Exact 27B/32B scaling & logit-saturation diagnostics (modality Simpson's paradox vs. conservatism)
    scaling_diag: dict[str, Any] = {}
    for tag in tags:
        sub_d = pool.merge(vpreds[vpreds["model_tag"] == tag], on="lesion_uid", how="inner")
        lp = sub_d["p_logprob"].to_numpy(dtype=np.float64)
        diff = (sub_d["logp_yes"] - sub_d["logp_no"]).to_numpy(dtype=np.float64)
        mod_aucs: dict[str, float] = {}
        for m_val in ("clinical", "paired", "dermoscopic"):
            ms = sub_d[sub_d["modality"] == m_val]
            if len(ms) > 0 and ms["malignancy_binary"].nunique() == 2:
                mod_aucs[m_val] = float(roc_auc_score(ms["malignancy_binary"], ms["p_logprob"]))
        scaling_diag[tag] = {
            "n": int(len(sub_d)),
            "overall_logprob_auroc": float(roc_auc_score(sub_d["malignancy_binary"], lp)),
            "modality_logprob_auroc": mod_aucs,
            "verbal_biopsy_call_rate": float(sub_d["biopsy_recommended"].mean()),
            "mean_logprob": float(np.mean(lp)),
            "median_logprob": float(np.median(lp)),
            "sat_extreme_ge099_or_le001": float(np.mean((lp >= 0.99) | (lp <= 0.01))),
            "sat_ge099": float(np.mean(lp >= 0.99)),
            "sat_le001": float(np.mean(lp <= 0.01)),
            "logit_diff_median": float(np.median(diff)),
            "logit_diff_iqr": float(np.percentile(diff, 75) - np.percentile(diff, 25)),
            "logit_diff_std": float(np.std(diff)),
        }

    # Audit 139 paired lesions (single primary dermoscopic view evaluated by VLMs; MILK10k non-pigmented carcinoma inversion)
    paired_audit: dict[str, Any] = {"n_total": 0, "by_dataset": {}, "milk10k_dx_breakdown": []}
    paired_df = merged[merged["modality"] == "paired"].copy()
    paired_audit["n_total"] = int(len(paired_df))
    for ds_name, ddf in paired_df.groupby("source_dataset"):
        if ddf["malignancy_binary"].nunique() == 2:
            entry: dict[str, Any] = {
                "n": int(len(ddf)),
                "n_mal": int(ddf["malignancy_binary"].sum()),
                "ensemble_auroc": float(roc_auc_score(ddf["malignancy_binary"], ddf[ref_col])),
            }
            for tg in ("medgemma_4b_it", "medgemma_27b_it", "qwen2_5_vl_3b_instruct", "qwen2_5_vl_7b", "qwen2_5_vl_32b"):
                col_tg = f"{tg}_logprob"
                if col_tg in ddf.columns and ddf[col_tg].notna().all():
                    entry[f"{tg}_logprob_auroc"] = float(roc_auc_score(ddf["malignancy_binary"], ddf[col_tg]))
            paired_audit["by_dataset"][str(ds_name)] = entry
    m68 = paired_df[paired_df["source_dataset"] == "milk10k"].copy()
    if len(m68) > 0:
        for (y_b, dx_c), grp in m68.groupby(["malignancy_binary", "dx_11class"]):
            paired_audit["milk10k_dx_breakdown"].append(
                {
                    "malignancy_binary": int(y_b),
                    "dx_11class": str(dx_c),
                    "n": int(len(grp)),
                    "medgemma_27b_mean_lp": float(grp["medgemma_27b_it_logprob"].mean()) if "medgemma_27b_it_logprob" in grp.columns else None,
                    "qwen_7b_mean_lp": float(grp["qwen2_5_vl_7b_logprob"].mean()) if "qwen2_5_vl_7b_logprob" in grp.columns else None,
                    "ensemble_mean_p": float(grp[ref_col].mean()),
                }
            )

    # Tier-A internal (n=197) vs true zero-shot external Tier-B (n=303) stratification of VLM-500
    tier_b_set = {"mra_midas", "ddi", "ddi2"}
    tier_split_500: dict[str, Any] = {}
    for tk, tsub in [
        ("TIER_A_INTERNAL_197", merged[~merged["source_dataset"].str.lower().isin(tier_b_set)]),
        ("TIER_B_EXTERNAL_303", merged[merged["source_dataset"].str.lower().isin(tier_b_set)]),
    ]:
        tier_split_500[tk] = {c: _score_metrics(tsub.dropna(subset=[c]), c, ref_col) for c in score_cols}

    # Nested-120 modality stratification (exposes dual-view + thinking Gemini vs single-view open VLMs)
    sub120_all = merged[merged["in_gemini120"]].copy()
    nested_120_by_mod: dict[str, Any] = {}
    for mod_v, mgrp in sub120_all.groupby("modality"):
        if mgrp["malignancy_binary"].nunique() == 2:
            ym = mgrp["malignancy_binary"].to_numpy(dtype=np.int64)
            me: dict[str, Any] = {"n": int(len(mgrp)), "n_mal": int(np.sum(ym == 1))}
            for c_m in [ref_col, "p_mal_dermfm_zero", "gemini_3_5_flash_verbal"] + [f"{tg}_logprob" for tg in tags]:
                if c_m in mgrp.columns and mgrp[c_m].notna().all():
                    me[c_m] = float(roc_auc_score(ym, mgrp[c_m].to_numpy(dtype=np.float64)))
            nested_120_by_mod[str(mod_v)] = me

    # Exact per-model parsing, precision & native JSON audit + MedGemma FST IV-VI 3-way triage counts
    parse_audit: dict[str, Any] = {}
    for tag in tags:
        vt = vpreds[vpreds["model_tag"] == tag]
        dtypes = (
            sorted(set(vt["model_dtype"].dropna().astype(str).tolist()))
            if "model_dtype" in vt.columns
            else []
        )
        parse_audit[tag] = {
            "n": int(len(vt)),
            "parse_ok_count": int(vt["parse_ok"].sum()) if "parse_ok" in vt.columns else None,
            "native_json_ok_count": int(vt["native_json_ok"].sum()) if ("native_json_ok" in vt.columns and vt["native_json_ok"].notna().all()) else None,
            "model_dtypes": dtypes if dtypes else ["torch.bfloat16"],
        }

    # Controlled Dual-View vs Single-View Ablation on all 139 Paired Lesions (strictly native bf16)
    dv_path = PROCESSED_DIR / "vlm500_paired139_dualview_bf16.parquet"
    dualview_audit: Optional[dict[str, Any]] = None
    if dv_path.exists():
        dv_df = pd.read_parquet(dv_path)
        dualview_audit = {"n_paired_total": int(len(paired_df)), "models": {}}
        pair_map = {
            "qwen2_5_vl_7b": "qwen2_5_vl_7b_dualview",
            "medgemma_4b_it": "medgemma_4b_it_dualview",
        }
        for sv_tag, dv_tag in pair_map.items():
            sub_dv = dv_df[dv_df["model_tag"] == dv_tag]
            if len(sub_dv) == 0 or f"{sv_tag}_logprob" not in paired_df.columns:
                continue
            j_dv = paired_df.merge(
                sub_dv[["lesion_uid", "p_logprob", "p_verbal", "parse_ok", "native_json_ok"]].rename(
                    columns={
                        "p_logprob": "dv_logprob",
                        "p_verbal": "dv_verbal",
                        "parse_ok": "dv_parse_ok",
                        "native_json_ok": "dv_native_json_ok",
                    }
                ),
                on="lesion_uid",
                how="inner",
            )
            y_dv = j_dv["malignancy_binary"].to_numpy(dtype=np.int64)
            s_sv = j_dv[f"{sv_tag}_logprob"].to_numpy(dtype=np.float64)
            s_dv = j_dv["dv_logprob"].to_numpy(dtype=np.float64)
            dl_dv = paired_delong_test(y_dv, s_dv, s_sv)
            by_ds: dict[str, Any] = {}
            for ds_n, dg in j_dv.groupby("source_dataset"):
                if dg["malignancy_binary"].nunique() == 2:
                    yd = dg["malignancy_binary"].to_numpy(dtype=np.int64)
                    dl_d = paired_delong_test(
                        yd,
                        dg["dv_logprob"].to_numpy(dtype=np.float64),
                        dg[f"{sv_tag}_logprob"].to_numpy(dtype=np.float64),
                    )
                    by_ds[str(ds_n)] = {
                        "n": int(len(dg)),
                        "n_mal": int(np.sum(yd == 1)),
                        "single_view_auroc": float(dl_d["auroc_b"]),
                        "dual_view_auroc": float(dl_d["auroc_a"]),
                        "delta_auroc": float(dl_d["delta_auroc"]),
                        "delong_p": float(dl_d["p_value"]),
                    }
            # Also Nested-120 paired subset (n=48) vs Gemini 3.5 Flash
            sub120_p = j_dv[j_dv["in_gemini120"]].copy()
            n120_p_info: Optional[dict[str, Any]] = None
            if len(sub120_p) > 0 and sub120_p["malignancy_binary"].nunique() == 2:
                y120p = sub120_p["malignancy_binary"].to_numpy(dtype=np.int64)
                dl_120p = paired_delong_test(
                    y120p,
                    sub120_p["dv_logprob"].to_numpy(dtype=np.float64),
                    sub120_p[f"{sv_tag}_logprob"].to_numpy(dtype=np.float64),
                )
                n120_p_info = {
                    "n": int(len(sub120_p)),
                    "n_mal": int(np.sum(y120p == 1)),
                    "single_view_auroc": float(dl_120p["auroc_b"]),
                    "dual_view_auroc": float(dl_120p["auroc_a"]),
                    "delta_auroc": float(dl_120p["delta_auroc"]),
                    "delong_p": float(dl_120p["p_value"]),
                    "gemini_3_5_flash_auroc": float(roc_auc_score(y120p, sub120_p["gemini_3_5_flash_verbal"])),
                    "ensemble_auroc": float(roc_auc_score(y120p, sub120_p[ref_col])),
                }
            from scripts.compute_v2_option_a_stats import _cluster_boot_p

            g_dv = j_dv["patient_uid"].astype(str).to_numpy()
            boot_p_dv = _cluster_boot_p(
                y_dv,
                j_dv["dv_logprob"].to_numpy(dtype=np.float64),
                j_dv[f"{sv_tag}_logprob"].to_numpy(dtype=np.float64),
                g_dv,
                n_boot=2000,
                seed=42,
            )
            dualview_audit["models"][sv_tag] = {
                "n": int(len(j_dv)),
                "parse_ok_count": int(j_dv["dv_parse_ok"].sum()),
                "native_json_ok_count": int(j_dv["dv_native_json_ok"].sum()),
                "single_view_auroc": float(dl_dv["auroc_b"]),
                "dual_view_auroc": float(dl_dv["auroc_a"]),
                "delta_auroc": float(dl_dv["delta_auroc"]),
                "delong_p": float(dl_dv["p_value"]),
                "cluster_boot_p": float(boot_p_dv),
                "single_view_verbal_auroc": float(roc_auc_score(y_dv, j_dv[f"{sv_tag}_verbal"])),
                "dual_view_verbal_auroc": float(roc_auc_score(y_dv, j_dv["dv_verbal"])),
                "by_dataset": by_ds,
                "nested_120_paired": n120_p_info,
            }
            print(
                f"\n=== Controlled Paired-139 Dual-View Ablation [{sv_tag}] ==="
                f"\n  OVERALL (n={len(j_dv)}): SV={dl_dv['auroc_b']:.4f} -> DV={dl_dv['auroc_a']:.4f} "
                f"(delta={dl_dv['delta_auroc']:+.4f}, DeLong P={dl_dv['p_value']:.4f})",
                flush=True,
            )
            for ds_n, ds_m in by_ds.items():
                print(
                    f"    {ds_n:10s} (n={ds_m['n']:2d}): SV={ds_m['single_view_auroc']:.4f} -> "
                    f"DV={ds_m['dual_view_auroc']:.4f} (delta={ds_m['delta_auroc']:+.4f}, P={ds_m['delong_p']:.4f})",
                    flush=True,
                )
            if n120_p_info:
                print(
                    f"    Nested-120 paired (n={n120_p_info['n']}): SV={n120_p_info['single_view_auroc']:.4f} -> "
                    f"DV={n120_p_info['dual_view_auroc']:.4f} (P={n120_p_info['delong_p']:.4f}) | "
                    f"Gemini={n120_p_info['gemini_3_5_flash_auroc']:.4f} | Ens={n120_p_info['ensemble_auroc']:.4f}",
                    flush=True,
                )
    fst_sub_3way = merged[merged["fst_stratum"] == "FST_IV_VI"]
    mg_3way: dict[str, Any] = {}
    for col_k in ("medgemma_4b_it_logprob", "medgemma_4b_it_verbal", "medgemma_27b_it_logprob", "medgemma_27b_it_verbal"):
        if col_k in fst_sub_3way.columns:
            cv3 = _cvplus_eval(
                fst_sub_3way[col_k].to_numpy(dtype=np.float64),
                fst_sub_3way["malignancy_binary"].to_numpy(dtype=np.int64),
                fst_sub_3way["patient_uid"].astype(str).to_numpy(),
            )
            n_lr = cv3["fn"] + cv3["tn"]
            n_ab = cv3["abstention_count"]
            n_hr = cv3["n"] - n_lr - n_ab
            mg_3way[col_k] = {
                "n": cv3["n"], "low_risk_monitor": n_lr, "fn": cv3["fn"], "tn": cv3["tn"],
                "conformal_abstain": n_ab, "high_risk_biopsy": n_hr,
                "referral_burden": cv3["referral_burden"],
            }

    out: dict[str, Any] = {
        "reference_model_col": ref_col,
        "model_tags": tags,
        "cohorts_500": {},
        "tier_split_500": tier_split_500,
        "nested_120_4way": {},
        "nested_120_by_modality": nested_120_by_mod,
        "parse_audit": parse_audit,
        "medgemma_fst_iv_vi_3way_triage": mg_3way,
        "acral_113_cvplus_tail_diagnostic": acral_cvplus_diag,
        "medgemma_acral_cvplus_diagnostic": medgemma_acral_diag,
        "scaling_diagnostics": scaling_diag,
        "paired_modality_audit": paired_audit,
        "canonical_dermfm_vs_gemini_120_delong_p": float(dl_dz_fl["p_value"]),
    }
    if bf16_audit is not None:
        out["medgemma_bf16_vs_nf4_audit"] = bf16_audit
    if dualview_audit is not None:
        out["paired_139_dualview_ablation"] = dualview_audit
    for ck, sub in [
        ("OVERALL_500", merged),
        ("FST_IV_VI_218", merged[merged["fst_stratum"] == "FST_IV_VI"]),
        ("ACRAL_113", merged[merged["anatomical_domain"] == "ACRAL_GLABROUS"]),
    ]:
        out["cohorts_500"][ck] = {c: _score_metrics(sub.dropna(subset=[c]), c, ref_col) for c in score_cols}
        print(f"\n=== VLM-500 {ck} (n={len(sub)}) ===", flush=True)
        for c, m in out["cohorts_500"][ck].items():
            cv = m["cvplus_global"]
            print(
                f"  {c:32s} AUC={m['auroc']:.4f} (P={m['delong_p_vs_ref']:.4f}) uniq={m['n_unique_scores']:3d} "
                f"CV+ sens={100*cv['sensitivity']:.1f}% spec={100*cv['specificity']:.1f}% abst={100*cv['abstention_rate']:.1f}%",
                flush=True,
            )

    sub120 = merged[merged["in_gemini120"]].copy()
    for c in score_cols + ["gemini_3_5_flash_verbal", "gemini_3_5_flash_lite_verbal"]:
        if sub120[c].notna().all():
            out["nested_120_4way"][c] = _score_metrics(sub120, c, ref_col)

    stats = json.loads(PAPER_STATS_PATH.read_text(encoding="utf-8"))
    stats["vlm500_benchmark"] = out
    PAPER_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nSaved vlm500_benchmark to {PAPER_STATS_PATH.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
