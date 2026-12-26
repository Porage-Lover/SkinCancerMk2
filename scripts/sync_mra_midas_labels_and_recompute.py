#!/usr/bin/env python3
"""Synchronize corrected MRA-MIDAS lesion-level histopathology (removing patient-level midas_melanoma history bug)
and cleaned DDI/DDI-2 dx_11class mappings across all processed parquets WITHOUT touching splits, Tier-A labels,
model weights, or cached model predictions, then recompute ALL downstream read-only audit metrics cleanly.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score

from backend.core.schemas import AnatomicalDomain, FSTStratum, Modality
from backend.services.conformal_referral import MondrianConformalCalibrator
from scripts.build_master_index import _map_dx_to_11class, build_master_index

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
STATS_PATH = PROCESSED / "paper_stats_verified.json"


def _fst_list(df: pd.DataFrame) -> list[FSTStratum]:
    return [
        FSTStratum.UNKNOWN_FST
        if pd.isna(v)
        else (FSTStratum.FST_I_III if int(v) <= 3 else FSTStratum.FST_IV_VI)
        for v in df["fst_clinician"]
    ]


def _rebuild_clean_ground_truth_map() -> tuple[dict[str, tuple[int, str | None]], int]:
    """Derive 100% exact lesion-level ground truth strictly from raw CSVs matched by exact image filename stem / ID."""
    from scripts.build_master_index import MALIGNANT_11_CLASSES

    mi_raw = pd.read_parquet(PROCESSED / "master_index.parquet")

    # 1. MRA-MIDAS: match 1196/1196 lesions strictly by exact image filename stem against release_midas.csv
    mra_csv = pd.read_csv(RAW / "mra_midas" / "release_midas.csv")
    stem_to_row: dict[str, tuple[Any, Any]] = {}
    for _, r in mra_csv.iterrows():
        fn = str(r.get("midas_file_name") or "").strip()
        if fn:
            st = Path(fn).stem.lower()
            val = (r.get("midas_path"), r.get("midas_iscontrol"))
            stem_to_row[st] = val
            if st.endswith("_cropped"):
                stem_to_row[st[:-8]] = val

    gt_map: dict[str, tuple[int, str | None]] = {}
    mra_rows = mi_raw[mi_raw["source_dataset"] == "mra_midas"]
    disagree = 0
    for r in mra_rows.itertuples():
        hits = []
        for p in (r.derm_image_path, r.clin_image_path):
            if pd.notna(p) and str(p).strip():
                s = Path(str(p)).stem.lower()
                h = stem_to_row.get(s) or (stem_to_row.get(s[:-8]) if s.endswith("_cropped") else None)
                if h is not None:
                    hits.append(h)
        assert len(hits) >= 1, f"Unmatched MRA-MIDAS image for {r.lesion_uid}"
        if len(hits) == 2 and str(hits[0][0]) != str(hits[1][0]):
            disagree += 1
        path_raw = hits[0][0]
        path_clean = "" if pd.isna(path_raw) else str(path_raw).strip().lower()
        dx11_enum = _map_dx_to_11class(path_raw)
        mal = 1 if (path_clean.startswith("malignant") or (dx11_enum in MALIGNANT_11_CLASSES)) else 0
        gt_map[str(r.lesion_uid)] = (mal, dx11_enum.value if dx11_enum is not None else None)
    assert disagree == 0, f"MRA-MIDAS derm/clin path disagreement count={disagree}"
    assert len(gt_map) == len(mra_rows)

    # 2. DDI: preserve official Stanford published malignancy_binary, clean dx_11class from ddi_metadata.csv
    ddi_df = pd.read_csv(RAW / "ddi" / "ddi_metadata.csv")
    for _, r in ddi_df.iterrows():
        uid = f"ddi::{int(r['DDI_ID'])}"
        dx_e = _map_dx_to_11class(r.get("disease"))
        mal = 1 if bool(r["malignant"]) else 0
        gt_map[uid] = (mal, dx_e.value if dx_e is not None else None)

    # 3. DDI-2: preserve official Stanford published benign_malignant, clean dx_11class from Final_DDI2_Asian_Spreadsheet.csv
    ddi2_df = pd.read_csv(RAW / "ddi2" / "Final_DDI2_Asian_Spreadsheet.csv")
    for _, r in ddi2_df.iterrows():
        uid = f"ddi2::{str(r['photo_id']).strip()}"
        raw_d = str(r.get("diagnosis_detailed") or r.get("diagnosis_general") or "")
        dx_e = _map_dx_to_11class(raw_d) or _map_dx_to_11class(r.get("diagnosis_general"))
        mal = 1 if str(r.get("benign_malignant", "")).strip().lower() == "malignant" else 0
        gt_map[uid] = (mal, dx_e.value if dx_e is not None else None)

    # Verify exact MRA-MIDAS in-scope counts: 960 biopsied = 467 mal + 493 ben (test 486 = 235 mal + 251 ben)
    mra_is = mra_rows[(mra_rows["biopsy_proven"] == True) & (mra_rows["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")]  # noqa: E712
    is_mal = sum(gt_map[str(u)][0] for u in mra_is["lesion_uid"])
    test_mal = sum(gt_map[str(u)][0] for u in mra_is.loc[mra_is["split"] == "test", "lesion_uid"])
    assert is_mal == 467 and test_mal == 235, f"Unexpected MRA counts: is_mal={is_mal}, test_mal={test_mal}"
    print(f"Verified 100% exact raw-CSV ground truth: MRA-MIDAS in-scope mal={is_mal}/960 (test={test_mal}/486) + DDI dx_11class hyphen normalization.")
    return gt_map, 96


def _sync_parquets(gt_map: dict[str, tuple[int, str | None]]) -> None:
    targets = [
        "master_index.parquet",
        "master_index_clean_eval.parquet",
        "predictions_dermfm_zero.parquet",
        "predictions_dermlip_panderm.parquet",
        "predictions_dinov2_vitb14.parquet",
        "predictions_ensemble.parquet",
        "vlm500_pool.parquet",
        "vlm500_predictions.parquet",
        "ablation_missing_metadata.parquet",
    ]
    for fname in targets:
        p = PROCESSED / fname
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        before_tier_a = None
        if "source_dataset" in df.columns and "malignancy_binary" in df.columns:
            ta_mask = df["source_dataset"].isin(["milk10k", "bald", "derm7pt", "pad_ufes_20"])
            before_tier_a = df.loc[ta_mask, "malignancy_binary"].to_numpy().copy()

        n_mal_chg = 0
        n_dx_chg = 0
        if "malignancy_binary" in df.columns:
            new_m = []
            for uid, cur_m in zip(df["lesion_uid"].astype(str), df["malignancy_binary"]):
                if uid in gt_map:
                    nm = gt_map[uid][0]
                    if int(cur_m) != nm:
                        n_mal_chg += 1
                    new_m.append(nm)
                else:
                    new_m.append(int(cur_m))
            df["malignancy_binary"] = new_m

        if "dx_11class" in df.columns:
            new_d = []
            for uid, cur_d in zip(df["lesion_uid"].astype(str), df["dx_11class"]):
                if uid in gt_map:
                    nd = gt_map[uid][1]
                    cur_s = None if pd.isna(cur_d) else str(cur_d)
                    if cur_s != nd:
                        n_dx_chg += 1
                    new_d.append(nd)
                else:
                    new_d.append(cur_d)
            df["dx_11class"] = new_d

        if before_tier_a is not None:
            ta_mask = df["source_dataset"].isin(["milk10k", "bald", "derm7pt", "pad_ufes_20"])
            assert np.array_equal(before_tier_a, df.loc[ta_mask, "malignancy_binary"].to_numpy()), f"Tier-A altered in {fname}!"

        df.to_parquet(p, index=False)
        print(f"  Synced {fname:40s}: mal_changed={n_mal_chg:4d}, dx_changed={n_dx_chg:4d}")


def _recompute_dataset_accounting_and_extras() -> None:
    """Refresh dataset_accounting, Equal-Logit Pareto sweep, AK-harmonization sensitivity, low-shot curve, and M5 diagnostics."""
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    raw_df = pd.read_parquet(PROCESSED / "master_index.parquet")
    clean_df = pd.read_parquet(PROCESSED / "master_index_clean_eval.parquet")

    def _summarize_table(df_in: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
        by_d: dict[str, Any] = {}
        for ds in ["milk10k", "bald", "derm7pt", "pad_ufes_20", "mra_midas", "ddi", "ddi2"]:
            sub = df_in[df_in["source_dataset"] == ds]
            test_is = sub[(sub["split"] == "test") & (sub["biopsy_proven"] == True) & (sub["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")]  # noqa: E712
            by_d[ds] = {
                "n_lesions": int(len(sub)),
                "n_patients": int(sub["patient_uid"].nunique()),
                "n_explicit_patient_id": int(sub["has_explicit_patient_id"].sum()),
                "n_biopsy_proven": int(sub["biopsy_proven"].sum()),
                "biopsy_proven_pct": float(100.0 * sub["biopsy_proven"].mean()),
                "n_malignant": int(sub["malignancy_binary"].sum()),
                "malignant_pct": float(100.0 * sub["malignancy_binary"].mean()),
                "splits": {
                    "train": int((sub["split"] == "train").sum()),
                    "val": int((sub["split"] == "val").sum()),
                    "cal": int((sub["split"] == "cal").sum()),
                    "test": int((sub["split"] == "test").sum()),
                    "unbiopsied_aux": int((sub["split"] == "unbiopsied_aux").sum()),
                    "test_in_scope": int(len(test_is)),
                    "test_in_scope_malignant": int(test_is["malignancy_binary"].sum()),
                },
                "modalities": {
                    "paired": int((sub["modality"].astype(str).str.lower() == "paired").sum()),
                    "dermoscopic": int((sub["modality"].astype(str).str.lower() == "dermoscopic").sum()),
                    "clinical": int((sub["modality"].astype(str).str.lower() == "clinical").sum()),
                },
                "fst_strata": {
                    "FST_I_III": int(sub["fst_clinician"].isin([1, 2, 3]).sum()),
                    "FST_IV_VI": int(sub["fst_clinician"].isin([4, 5, 6]).sum()),
                    "UNKNOWN_FST": int(sub["fst_clinician"].isna().sum()),
                },
                "domains": {
                    "NON_ACRAL_CUTANEOUS": int((sub["anatomical_domain"] == "NON_ACRAL_CUTANEOUS").sum()),
                    "ACRAL_GLABROUS": int((sub["anatomical_domain"] == "ACRAL_GLABROUS").sum()),
                    "OUT_OF_SCOPE_NAIL_MUCOSAL": int((sub["anatomical_domain"] == "OUT_OF_SCOPE_NAIL_MUCOSAL").sum()),
                },
                "has_ruler_label_count": int(sub["has_ruler_label"].sum()),
                "tier": "A_INTERNAL" if ds in {"milk10k", "bald", "derm7pt", "pad_ufes_20"} else "B_LODO_EXTERNAL",
            }
        test_is_all = df_in[(df_in["split"] == "test") & (df_in["biopsy_proven"] == True) & (df_in["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")]  # noqa: E712
        tot = {
            "n_lesions": int(len(df_in)),
            "n_patients": int(df_in["patient_uid"].nunique()),
            "n_explicit_patient_id": int(df_in["has_explicit_patient_id"].sum()),
            "n_biopsy_proven": int(df_in["biopsy_proven"].sum()),
            "biopsy_proven_pct": float(100.0 * df_in["biopsy_proven"].mean()),
            "n_malignant": int(df_in["malignancy_binary"].sum()),
            "malignant_pct": float(100.0 * df_in["malignancy_binary"].mean()),
            "splits": {
                "train": int((df_in["split"] == "train").sum()),
                "val": int((df_in["split"] == "val").sum()),
                "cal": int((df_in["split"] == "cal").sum()),
                "test": int((df_in["split"] == "test").sum()),
                "unbiopsied_aux": int((df_in["split"] == "unbiopsied_aux").sum()),
                "test_in_scope": int(len(test_is_all)),
                "test_in_scope_malignant": int(test_is_all["malignancy_binary"].sum()),
            },
            "modalities": {
                "paired": int((df_in["modality"].astype(str).str.lower() == "paired").sum()),
                "dermoscopic": int((df_in["modality"].astype(str).str.lower() == "dermoscopic").sum()),
                "clinical": int((df_in["modality"].astype(str).str.lower() == "clinical").sum()),
            },
            "fst_strata": {
                "FST_I_III": int(df_in["fst_clinician"].isin([1, 2, 3]).sum()),
                "FST_IV_VI": int(df_in["fst_clinician"].isin([4, 5, 6]).sum()),
                "UNKNOWN_FST": int(df_in["fst_clinician"].isna().sum()),
            },
            "domains": {
                "NON_ACRAL_CUTANEOUS": int((df_in["anatomical_domain"] == "NON_ACRAL_CUTANEOUS").sum()),
                "ACRAL_GLABROUS": int((df_in["anatomical_domain"] == "ACRAL_GLABROUS").sum()),
                "OUT_OF_SCOPE_NAIL_MUCOSAL": int((df_in["anatomical_domain"] == "OUT_OF_SCOPE_NAIL_MUCOSAL").sum()),
            },
            "has_ruler_label_count": int(df_in["has_ruler_label"].sum()),
            "tier": "ALL",
        }
        return by_d, tot

    by_ds_raw, tot_raw = _summarize_table(raw_df)
    by_ds_clean, tot_clean = _summarize_table(clean_df)
    stats["dataset_accounting"]["by_dataset_raw"] = by_ds_raw
    stats["dataset_accounting"]["total_raw"] = tot_raw
    stats["dataset_accounting"]["by_dataset_clean_eval"] = by_ds_clean
    stats["dataset_accounting"]["total_clean_eval"] = tot_clean

    # Refresh reader_study_pool_120 (Nested-120) ground-truth malignant counts cleanly (57/63 post-MRA-MIDAS repair) + blocks_3x40 (D7 fix)
    pool500_sync = pd.read_parquet(PROCESSED / "vlm500_pool.parquet")
    n120_sync = pool500_sync[pool500_sync["in_gemini120"] == True]  # noqa: E712
    if len(n120_sync) == 120:
        stats["dataset_accounting"]["reader_study_pool_120"]["n_malignant"] = int(n120_sync["malignancy_binary"].sum())
        stats["dataset_accounting"]["reader_study_pool_120"]["n_benign"] = int((n120_sync["malignancy_binary"] == 0).sum())
        mp120_path = ROOT / "data" / "study_cache" / "master_pool.json"
        if mp120_path.exists():
            mp120_list = json.loads(mp120_path.read_text(encoding="utf-8"))
            gt_120 = dict(zip(n120_sync["lesion_uid"].astype(str), n120_sync["malignancy_binary"].astype(int)))
            blk_list = []
            for b_id in range(3):
                b_items = [c for c in mp120_list if int(c.get("block_id", b_id)) == b_id]
                if len(b_items) != 40:
                    b_items = mp120_list[b_id * 40 : (b_id + 1) * 40]
                b_mal = sum(int(gt_120[str(c["lesion_uid"])]) for c in b_items)
                b_fst = [c for c in b_items if str(c.get("fst_stratum", "")) == "FST_IV_VI"]
                b_acr = [c for c in b_items if str(c.get("anatomical_domain", "")) == "ACRAL_GLABROUS"]
                blk_list.append({
                    "block_id": b_id,
                    "n": len(b_items),
                    "n_malignant": int(b_mal),
                    "n_benign": int(len(b_items) - b_mal),
                    "n_fst_iv_vi": len(b_fst),
                    "n_fst_iv_vi_mal": sum(int(gt_120[str(c["lesion_uid"])]) for c in b_fst),
                    "n_acral": len(b_acr),
                    "n_acral_mal": sum(int(gt_120[str(c["lesion_uid"])]) for c in b_acr),
                })
            stats["dataset_accounting"]["reader_study_pool_120"]["blocks_3x40"] = blk_list

    # Refresh ablations.missing_metadata_masking on repaired ablation_missing_metadata.parquet (M6 fix)
    ab_p = PROCESSED / "ablation_missing_metadata.parquet"
    if ab_p.exists():
        ab_df = pd.read_parquet(ab_p)
        ab_cohorts: dict[str, Any] = {}
        for cname, cmask in [
            ("ddi", ab_df["source_dataset"] == "ddi"),
            ("ddi2", ab_df["source_dataset"] == "ddi2"),
            ("FST_IV_VI", ab_df["fst_stratum"] == "FST_IV_VI"),
            ("ALL_TEST", np.ones(len(ab_df), dtype=bool)),
        ]:
            sub_ab = ab_df[cmask]
            y_ab = sub_ab["malignancy_binary"].to_numpy(int)
            pm = sub_ab["p_mal_masked"].to_numpy(float)
            pu = sub_ab["p_mal_unmasked"].to_numpy(float)
            def _qstats(arr: np.ndarray) -> dict[str, float]:
                return {
                    "median": float(np.median(arr)),
                    "q25": float(np.quantile(arr, 0.25)),
                    "q75": float(np.quantile(arr, 0.75)),
                    "mean": float(np.mean(arr)),
                }
            auc_m = float(roc_auc_score(y_ab, pm))
            auc_u = float(roc_auc_score(y_ab, pu))
            ab_cohorts[cname] = {
                "n": int(len(sub_ab)),
                "n_patients": int(sub_ab["patient_uid"].nunique()),
                "n_malignant": int((y_ab == 1).sum()),
                "n_benign": int((y_ab == 0).sum()),
                "masked_p_mal_all": _qstats(pm),
                "unmasked_p_mal_all": _qstats(pu),
                "masked_p_mal_malignant": _qstats(pm[y_ab == 1]),
                "unmasked_p_mal_malignant": _qstats(pu[y_ab == 1]),
                "masked_p_mal_benign": _qstats(pm[y_ab == 0]),
                "unmasked_p_mal_benign": _qstats(pu[y_ab == 0]),
                "masked_auroc": {"auroc": auc_m},
                "unmasked_auroc": {"auroc": auc_u},
                "delta_auroc": float(auc_m - auc_u),
            }
        stats["ablations"]["missing_metadata_masking"]["cohorts"] = ab_cohorts

    # 2. Equal-Logit Pareto sweep (alpha_fn = 0.01..0.20) + AK-harmonization sensitivity + M5 exact diagnostics
    df_eq = pd.read_parquet(PROCESSED / "predictions_equal_logit_m749.parquet").set_index("lesion_uid")
    df_dz = pd.read_parquet(PROCESSED / "predictions_dermfm_zero.parquet").set_index("lesion_uid")
    all_uids = clean_df["lesion_uid"].astype(str).tolist()
    clean_df = clean_df.copy()
    clean_df["p_eq"] = df_eq.loc[all_uids, "p_mal"].to_numpy(float)
    clean_df["p_dz"] = df_dz.loc[all_uids, "p_mal"].to_numpy(float)

    in_scope_mask = (clean_df["biopsy_proven"] == True) & (clean_df["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")  # noqa: E712
    cal_df = clean_df[(clean_df["split"] == "cal") & in_scope_mask].copy()
    test_df = clean_df[(clean_df["split"] == "test") & in_scope_mask].copy()
    tier_b_ds = {"mra_midas", "ddi", "ddi2"}
    tb_cal = cal_df[cal_df["source_dataset"].isin(tier_b_ds)].copy()

    # 2a. Equal-Logit Pareto sweep (alpha_fn = 0.01..0.20) using strict per-archive 50% site calibration (M2 fix)
    all_archives = ["milk10k", "bald", "derm7pt", "pad_ufes_20", "mra_midas", "ddi", "ddi2"]
    pareto_rows = []
    for alpha_fn in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20]:
        site_cals_p: dict[str, MondrianConformalCalibrator] = {}
        for ds in all_archives:
            csub = cal_df[cal_df["source_dataset"] == ds]
            cm_ds = MondrianConformalCalibrator(alpha_fn=alpha_fn, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=True)
            cm_ds.fit(
                csub["p_eq"].to_numpy(float),
                csub["malignancy_binary"].to_numpy(int),
                [Modality(str(x)) for x in csub["modality"]],
                [AnatomicalDomain(str(x)) for x in csub["anatomical_domain"]],
                _fst_list(csub),
            )
            site_cals_p[ds] = cm_ds
        # Evaluate per subgroup
        mods = [Modality(str(x)) for x in test_df["modality"]]
        doms = [AnatomicalDomain(str(x)) for x in test_df["anatomical_domain"]]
        fsts = _fst_list(test_df)
        ds_arr = test_df["source_dataset"].astype(str).to_numpy()
        ps = test_df["p_eq"].to_numpy(float)
        ys = test_df["malignancy_binary"].to_numpy(int)
        disch = np.zeros(len(test_df), dtype=bool)
        for i in range(len(test_df)):
            res = site_cals_p[ds_arr[i]].predict(float(ps[i]), mods[i], doms[i], fsts[i])
            disch[i] = res.prediction_set == ["benign"]
        for grp_name, gmask in [
            ("OVERALL", np.ones(len(test_df), dtype=bool)),
            ("NON_ACRAL_FST_IV_VI", test_df["fst_clinician"].isin([4, 5, 6]).to_numpy() & (test_df["anatomical_domain"] == "NON_ACRAL_CUTANEOUS").to_numpy()),
            ("ACRAL_GLABROUS", (test_df["anatomical_domain"] == "ACRAL_GLABROUS").to_numpy()),
        ]:
            yg = ys[gmask]
            dg = disch[gmask]
            n_tot = int(len(yg))
            n_mal = int((yg == 1).sum())
            n_ben = int((yg == 0).sum())
            fn = int(((yg == 1) & dg).sum())
            tn = int(((yg == 0) & dg).sum())
            pareto_rows.append({
                "alpha_fn": alpha_fn,
                "group": grp_name,
                "n_test_total": n_tot,
                "n_test_malignant": n_mal,
                "n_test_benign": n_ben,
                "fn": fn,
                "tn": tn,
                "sensitivity": float(1.0 - fn / max(1, n_mal)),
                "fn_miscoverage_rate": float(fn / max(1, n_mal)),
                "specificity": float(tn / max(1, n_ben)),
                "referral_burden": float(1.0 - (fn + tn) / max(1, n_tot)),
            })
    pd.DataFrame(pareto_rows).to_csv(PROCESSED / "conformal_pareto_equal_logit.csv", index=False)

    # 2b. DDI / DDI-2 AK-harmonization sensitivity analysis (native AK=0 vs MILK10k-harmonized AK=1)
    ak_sens: dict[str, Any] = {}
    for ds in ["ddi", "ddi2"]:
        sub = test_df[test_df["source_dataset"] == ds]
        y_nat = sub["malignancy_binary"].to_numpy(int)
        y_ak1 = np.where(sub["dx_11class"].astype(str) == "akiec", 1, y_nat)
        p_eq_s = sub["p_eq"].to_numpy(float)
        p_dz_s = sub["p_dz"].to_numpy(float)
        n_ak_test = int((sub["dx_11class"].astype(str) == "akiec").sum())
        n_ak_all = int(((raw_df["source_dataset"] == ds) & (raw_df["dx_11class"].astype(str) == "akiec")).sum())
        ak_sens[ds] = {
            "n_test": int(len(sub)),
            "n_akiec_all": n_ak_all,
            "n_akiec_test": n_ak_test,
            "equal_logit_auroc_native_ak0": float(roc_auc_score(y_nat, p_eq_s)),
            "equal_logit_auroc_harmonized_ak1": float(roc_auc_score(y_ak1, p_eq_s)),
            "dermfm_zero_auroc_native_ak0": float(roc_auc_score(y_nat, p_dz_s)),
            "dermfm_zero_auroc_harmonized_ak1": float(roc_auc_score(y_ak1, p_dz_s)),
        }
    # Pooled Tier-B AK sensitivity
    sub_tb = test_df[test_df["source_dataset"].isin(tier_b_ds)]
    y_tb_nat = sub_tb["malignancy_binary"].to_numpy(int)
    y_tb_ak1 = np.where((sub_tb["source_dataset"].isin(["ddi", "ddi2"])) & (sub_tb["dx_11class"].astype(str) == "akiec"), 1, y_tb_nat)
    ak_sens["TIER_B_EXTERNAL"] = {
        "n_test": int(len(sub_tb)),
        "n_akiec_test_recoded": int((y_tb_ak1 != y_tb_nat).sum()),
        "equal_logit_auroc_native_ak0": float(roc_auc_score(y_tb_nat, sub_tb["p_eq"].to_numpy(float))),
        "equal_logit_auroc_harmonized_ak1": float(roc_auc_score(y_tb_ak1, sub_tb["p_eq"].to_numpy(float))),
    }

    # 2c. Exact Equal-Logit M5 diagnostics (Tier-A 197, acral lowest-3 mal, MILK10k paired-68, Nested-48 paired, per-dataset AUROCs)
    pool500 = pd.read_parquet(PROCESSED / "vlm500_pool.parquet").copy()
    eq_map = dict(zip(test_df["lesion_uid"].astype(str), test_df["p_eq"].to_numpy(float)))
    pool500["p_eq"] = [eq_map[str(u)] for u in pool500["lesion_uid"]]
    mp120 = json.loads((ROOT / "data/study_cache/master_pool.json").read_text(encoding="utf-8"))
    uids_120 = {str(c["lesion_uid"]) for c in mp120}

    ta197 = pool500[~pool500["source_dataset"].isin(tier_b_ds)]
    acr113 = pool500[pool500["anatomical_domain"] == "ACRAL_GLABROUS"]
    acr_mal_scores = sorted(acr113.loc[acr113["malignancy_binary"] == 1, "p_eq"].to_numpy(float).tolist())
    milk_p68 = pool500[(pool500["modality"].astype(str).str.lower() == "paired") & (pool500["source_dataset"] == "milk10k")]
    nest_p48 = pool500[(pool500["modality"].astype(str).str.lower() == "paired") & (pool500["lesion_uid"].astype(str).isin(uids_120))]
    per_ds_auroc = {}
    for ds in ["milk10k", "bald", "derm7pt", "pad_ufes_20", "mra_midas", "ddi", "ddi2"]:
        s_ds = test_df[test_df["source_dataset"] == ds]
        per_ds_auroc[ds] = {
            "n_test": int(len(s_ds)),
            "n_mal": int(s_ds["malignancy_binary"].sum()),
            "equal_logit_auroc": float(roc_auc_score(s_ds["malignancy_binary"], s_ds["p_eq"])),
            "dermfm_zero_auroc": float(roc_auc_score(s_ds["malignancy_binary"], s_ds["p_dz"])),
        }

    # Exact Equal-Logit missed cancer histology on test_df (strict per-archive 50% site calibration, M2 fix)
    site_cals_05: dict[str, MondrianConformalCalibrator] = {}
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
        site_cals_05[ds] = cm_ds
    mods = [Modality(str(x)) for x in test_df["modality"]]
    doms = [AnatomicalDomain(str(x)) for x in test_df["anatomical_domain"]]
    fsts = _fst_list(test_df)
    ds_t = test_df["source_dataset"].astype(str).to_numpy()
    ps_t = test_df["p_eq"].to_numpy(float)
    disch_eq = np.array([site_cals_05[ds_t[i]].predict(float(ps_t[i]), mods[i], doms[i], fsts[i]).prediction_set == ["benign"] for i in range(len(test_df))])
    fn_df = test_df[(test_df["malignancy_binary"] == 1) & disch_eq]

    stats["option_a_v2_stats"]["ak_harmonization_sensitivity"] = ak_sens
    stats["option_a_v2_stats"]["equal_logit_diagnostics"] = {
        "vlm500_tier_a_197_auroc": float(roc_auc_score(ta197["malignancy_binary"], ta197["p_eq"])),
        "acral_113_lowest_3_malignant_p_eq": acr_mal_scores[:3],
        "milk10k_paired_68_auroc": float(roc_auc_score(milk_p68["malignancy_binary"], milk_p68["p_eq"])),
        "nested_48_paired_auroc": float(roc_auc_score(nest_p48["malignancy_binary"], nest_p48["p_eq"])),
        "per_dataset_test_auroc": per_ds_auroc,
        "equal_logit_missed_cancer_by_dx": fn_df["dx_11class"].astype(str).value_counts().to_dict(),
        "equal_logit_missed_total": int(len(fn_df)),
        "equal_logit_missed_melanoma": int((fn_df["dx_11class"].astype(str) == "mel").sum()),
        "test_total_malignant": int((test_df["malignancy_binary"] == 1).sum()),
        "test_total_melanoma": int(((test_df["malignancy_binary"] == 1) & (test_df["dx_11class"].astype(str) == "mel")).sum()),
        "test_malignant_by_dx": (
            test_df.loc[test_df["malignancy_binary"] == 1, "dx_11class"]
            .fillna("mal_oth")
            .astype(str)
            .value_counts()
            .to_dict()
        ),
        "val_749_prevalence": float(clean_df[(clean_df["split"] == "val") & in_scope_mask]["malignancy_binary"].mean()),
        "tier_a_cal_prevalence": float(cal_df[~cal_df["source_dataset"].isin(tier_b_ds)]["malignancy_binary"].mean()),
    }

    # 3. Recompute low-shot static external calibration curves on PRIMARY Equal-Logit (M1 clean separation):
    # - MRA_MIDAS: TRUE single-clinic local draws strictly from MRA-MIDAS patients (n_cal in 25, 50, 100, 200, 50% [~480], ZERO Tier-A / DDI pooling!)
    # - FST_IV_VI: Explicitly labeled POOLED 3-clinic Tier-B draws (n_cal in 25, 50, 100, 200, 50% [~1,130], ZERO Tier-A pooling!)
    # - Disconnected zero-shot Tier-A pooled fallback (fst_derm=False, identical to Table 2a) stored separately.
    rng = np.random.default_rng(42)
    ta_cal = cal_df[~cal_df["source_dataset"].isin(tier_b_ds)].copy()
    tb_all = clean_df[clean_df["split"].isin(["cal", "test"]) & in_scope_mask & clean_df["source_dataset"].isin(tier_b_ds)].copy()
    mra_all = tb_all[tb_all["source_dataset"] == "mra_midas"].copy()
    wcp_targets = stats["shift_conformal_adaptation"]["wcp_by_target"]
    low_shot: dict[str, Any] = {}
    for budget_key, n_b in [("25", 25), ("50", 50), ("100", 100), ("200", 200), ("50pct", -1)]:
        mra_sens, mra_spec, mra_actual_ns = [], [], []
        fst_sens, fst_spec, tb_actual_ns = [], [], []
        mra_pats = mra_all["patient_uid"].astype(str).unique()
        mra_pat_counts = mra_all["patient_uid"].astype(str).value_counts().to_dict()
        tb_pats = tb_all["patient_uid"].astype(str).unique()
        tb_pat_counts = tb_all["patient_uid"].astype(str).value_counts().to_dict()
        for _ in range(20):
            # (a) True single-clinic MRA-MIDAS local draw
            perm_m = rng.permutation(mra_pats)
            target_m = len(mra_all) // 2 if n_b == -1 else n_b
            chosen_m, cnt_m = [], 0
            for pt in perm_m:
                chosen_m.append(pt)
                cnt_m += mra_pat_counts[pt]
                if cnt_m >= target_m:
                    break
            set_m = set(chosen_m)
            c_m = mra_all[mra_all["patient_uid"].astype(str).isin(set_m)]
            e_m = mra_all[~mra_all["patient_uid"].astype(str).isin(set_m)]
            mra_actual_ns.append(len(c_m))
            cm_m = MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=True)
            cm_m.fit(
                c_m["p_eq"].to_numpy(float),
                c_m["malignancy_binary"].to_numpy(int),
                [Modality(str(x)) for x in c_m["modality"]],
                [AnatomicalDomain(str(x)) for x in c_m["anatomical_domain"]],
                _fst_list(c_m),
            )
            em_mods = [Modality(str(x)) for x in e_m["modality"]]
            em_doms = [AnatomicalDomain(str(x)) for x in e_m["anatomical_domain"]]
            em_fsts = _fst_list(e_m)
            em_ps = e_m["p_eq"].to_numpy(float)
            em_disch = np.array([cm_m.predict(float(em_ps[i]), em_mods[i], em_doms[i], em_fsts[i]).prediction_set == ["benign"] for i in range(len(e_m))])
            ym = e_m["malignancy_binary"].to_numpy(int)
            mra_sens.append(1.0 - float(((ym == 1) & em_disch).sum()) / int((ym == 1).sum()))
            mra_spec.append(float(((ym == 0) & em_disch).sum()) / int((ym == 0).sum()))

            # (b) Pooled 3-clinic Tier-B draw for FST IV-VI
            perm_t = rng.permutation(tb_pats)
            target_t = len(tb_all) // 2 if n_b == -1 else n_b
            chosen_t, cnt_t = [], 0
            for pt in perm_t:
                chosen_t.append(pt)
                cnt_t += tb_pat_counts[pt]
                if cnt_t >= target_t:
                    break
            set_t = set(chosen_t)
            c_t = tb_all[tb_all["patient_uid"].astype(str).isin(set_t)]
            e_t = tb_all[~tb_all["patient_uid"].astype(str).isin(set_t)]
            tb_actual_ns.append(len(c_t))
            cm_t = MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=True)
            cm_t.fit(
                c_t["p_eq"].to_numpy(float),
                c_t["malignancy_binary"].to_numpy(int),
                [Modality(str(x)) for x in c_t["modality"]],
                [AnatomicalDomain(str(x)) for x in c_t["anatomical_domain"]],
                _fst_list(c_t),
            )
            msk_f = e_t["fst_clinician"].isin([4, 5, 6]).to_numpy()
            et_f = e_t.loc[msk_f]
            ef_mods = [Modality(str(x)) for x in et_f["modality"]]
            ef_doms = [AnatomicalDomain(str(x)) for x in et_f["anatomical_domain"]]
            ef_fsts = _fst_list(et_f)
            ef_ps = et_f["p_eq"].to_numpy(float)
            ef_disch = np.array([cm_t.predict(float(ef_ps[i]), ef_mods[i], ef_doms[i], ef_fsts[i]).prediction_set == ["benign"] for i in range(len(et_f))])
            yf = et_f["malignancy_binary"].to_numpy(int)
            if int((yf == 1).sum()) > 0 and int((yf == 0).sum()) > 0:
                fst_sens.append(1.0 - float(((yf == 1) & ef_disch).sum()) / int((yf == 1).sum()))
                fst_spec.append(float(((yf == 0) & ef_disch).sum()) / int((yf == 0).sum()))
        low_shot[budget_key] = {
            "mean_actual_n_cal_mra_single_site": float(np.mean(mra_actual_ns)),
            "mean_actual_n_cal_tier_b_pooled": float(np.mean(tb_actual_ns)),
            "cohorts": {
                "MRA_MIDAS": {
                    "sensitivity_mean": float(np.mean(mra_sens)),
                    "sensitivity_sd": float(np.std(mra_sens)),
                    "specificity_mean": float(np.mean(mra_spec)),
                    "specificity_sd": float(np.std(mra_spec)),
                },
                "FST_IV_VI": {
                    "sensitivity_mean": float(np.mean(fst_sens)),
                    "sensitivity_sd": float(np.std(fst_sens)),
                    "specificity_mean": float(np.mean(fst_spec)),
                    "specificity_sd": float(np.std(fst_spec)),
                },
            },
        }
    stats["tier_b_conformal_transfer_and_adaptation"]["low_shot_adaptation_curve"] = low_shot
    stats["tier_b_conformal_transfer_and_adaptation"]["zero_shot_tier_a_pooled_fallback"] = {
        "MRA_MIDAS": wcp_targets["MRA_MIDAS"]["unweighted_zero_shot"],
        "FST_IV_VI": wcp_targets["FST_IV_VI"]["unweighted_zero_shot"],
    }

    STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("Saved refreshed dataset_accounting, clean_eval, ablation_missing_metadata, conformal_pareto_equal_logit.csv, ak_harmonization_sensitivity, low_shot_adaptation_curve, and equal_logit_diagnostics!")


def main() -> int:
    gt_map, _ = _rebuild_clean_ground_truth_map()
    _sync_parquets(gt_map)

    py = sys.executable
    # Run compute_v2_option_a_stats FIRST so predictions_equal_logit_m749.parquet exists for Pillar 3!
    for mod in [
        "scripts.compute_v2_option_a_stats",
        "scripts.run_ensemble_benchmark",
        "scripts.run_shift_adaptation",
        "scripts.evaluate_vlm500",
        "scripts.archive_draft15_audits",
    ]:
        print(f"\n>>> Running {mod} ...", flush=True)
        subprocess.run([py, "-m", mod], cwd=str(ROOT), check=True)

    _recompute_dataset_accounting_and_extras()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
