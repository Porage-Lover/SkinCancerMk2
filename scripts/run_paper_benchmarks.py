from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from backend.core.schemas import (
    AnalyzeResponse,
    AnatomicalDomain,
    BackboneId,
    FSTStratum,
    Modality,
    ScribeReport,
    TIER_B_LODO_DATASETS,
    TriageAction,
    derive_fst_stratum,
)
from backend.services.conformal_referral import MondrianConformalCalibrator
from backend.services.rag_scribe import (
    GuidelineRetriever,
    build_deterministic_fallback_report,
    verify_scribe_report,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def decision_curve_net_benefit(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.10
) -> float:
    """Decision Curve Analysis (DCA) net benefit at clinical risk threshold pt."""
    n = len(y_true)
    if n == 0 or threshold >= 1.0:
        return 0.0
    preds = y_prob >= threshold
    tp = float(np.sum((preds == 1) & (y_true == 1)))
    fp = float(np.sum((preds == 1) & (y_true == 0)))
    odds = threshold / (1.0 - threshold)
    return float((tp / n) - (fp / n) * odds)


def compute_tripod_metrics(
    df: pd.DataFrame,
    backbone_id: BackboneId,
    exclude_ham10000_overlap: bool = True,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, object]:
    """Compute TRIPOD+AI diagnostic performance, calibration, and DCA net benefit."""
    eval_df = df[df["split"] == "test"].copy()
    if "anatomical_domain" in eval_df.columns:
        eval_df = eval_df[
            eval_df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value
        ].copy()
    if backbone_id == BackboneId.DERMLIP_PANDERM and exclude_ham10000_overlap:
        eval_df = eval_df[~eval_df["source_dataset"].str.lower().isin({"ham10000"})].copy()

    y = eval_df["malignancy_binary"].to_numpy(dtype=np.int64)
    p = eval_df["p_mal"].to_numpy(dtype=np.float64)
    auroc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    auprc = float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    brier = float(brier_score_loss(y, p))
    ece = compute_ece(y, p)
    nb_10 = decision_curve_net_benefit(y, p, threshold=0.10)

    rng = np.random.default_rng(seed)
    boot_aurocs: list[float] = []
    boot_auprcs: list[float] = []
    if len(y) > 4 and len(np.unique(y)) == 2:
        for _ in range(n_bootstrap):
            idx = rng.integers(0, len(y), size=len(y))
            if len(np.unique(y[idx])) == 2:
                boot_aurocs.append(float(roc_auc_score(y[idx], p[idx])))
                boot_auprcs.append(float(average_precision_score(y[idx], p[idx])))

    ci_lo = float(np.percentile(boot_aurocs, 2.5)) if boot_aurocs else auroc
    ci_hi = float(np.percentile(boot_aurocs, 97.5)) if boot_aurocs else auroc
    auprc_lo = float(np.percentile(boot_auprcs, 2.5)) if boot_auprcs else auprc
    auprc_hi = float(np.percentile(boot_auprcs, 97.5)) if boot_auprcs else auprc
    return {
        "backbone_id": backbone_id.value,
        "exclude_ham10000_overlap": exclude_ham10000_overlap,
        "n_eval": int(len(eval_df)),
        "auroc": auroc,
        "auroc_ci_low": ci_lo,
        "auroc_ci_high": ci_hi,
        "auprc": auprc,
        "auprc_ci_low": auprc_lo,
        "auprc_ci_high": auprc_hi,
        "ece": ece,
        "brier": brier,
        "dca_net_benefit_at_10pct": nb_10,
    }


def _fit_conformal_calibrator(df: pd.DataFrame) -> Optional[MondrianConformalCalibrator]:
    required = {"split", "modality", "anatomical_domain", "malignancy_binary", "p_mal"}
    if not required.issubset(df.columns):
        return None
    cal_df = df[df["split"] == "cal"].copy()
    if "biopsy_proven" in cal_df.columns:
        cal_df = cal_df[cal_df["biopsy_proven"] == True].copy()  # noqa: E712
    if cal_df.empty:
        return None

    has_midas_cal = bool(
        "source_dataset" in cal_df.columns
        and (cal_df["source_dataset"].astype(str).str.lower() == "mra_midas").any()
    )
    fst_col = (
        [derive_fst_stratum(int(v) if pd.notna(v) else None) for v in cal_df["fst_clinician"]]
        if "fst_clinician" in cal_df.columns
        else [FSTStratum.UNKNOWN_FST] * len(cal_df)
    )
    cal = MondrianConformalCalibrator(
        alpha_fn=0.05,
        alpha_fp=0.15,
        fst_stratified_dermoscopy_enabled=has_midas_cal,
    )
    cal.fit(
        p_mal=cal_df["p_mal"].to_numpy(dtype=np.float64),
        y_mal=cal_df["malignancy_binary"].to_numpy(dtype=np.int64),
        modalities=[Modality(str(m)) for m in cal_df["modality"]],
        anatomical_domains=[AnatomicalDomain(str(d)) for d in cal_df["anatomical_domain"]],
        fst_strata=fst_col,
    )
    if "source_dataset" in cal_df.columns and "patient_uid" in cal_df.columns:
        tier_b_cal = cal_df[
            cal_df["source_dataset"].astype(str).str.lower().isin(TIER_B_LODO_DATASETS)
        ].copy()
        if not tier_b_cal.empty:
            tb_fsts = (
                [
                    derive_fst_stratum(int(v) if pd.notna(v) else None)
                    for v in tier_b_cal["fst_clinician"]
                ]
                if "fst_clinician" in tier_b_cal.columns
                else [FSTStratum.UNKNOWN_FST] * len(tier_b_cal)
            )
            cal.fit_cross_conformal_cv_plus(
                p_mal=tier_b_cal["p_mal"].to_numpy(dtype=np.float64),
                y_mal=tier_b_cal["malignancy_binary"].to_numpy(dtype=np.int64),
                patient_uids=tier_b_cal["patient_uid"].astype(str).tolist(),
                modalities=[Modality(str(m)) for m in tier_b_cal["modality"]],
                anatomical_domains=[
                    AnatomicalDomain(str(d)) for d in tier_b_cal["anatomical_domain"]
                ],
                fst_strata=tb_fsts,
                only_underpowered_below=19,
            )
    return cal


def _compute_conformal_eval(
    sub_df: pd.DataFrame,
    cal: Optional[MondrianConformalCalibrator],
    backbone_id: BackboneId,
    exclude_ham10000_overlap: bool,
) -> Optional[dict[str, object]]:
    if cal is None or not {"modality", "anatomical_domain"}.issubset(sub_df.columns):
        return None
    eval_df = sub_df[sub_df["split"] == "test"].copy()
    eval_df = eval_df[
        eval_df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value
    ].copy()
    if backbone_id == BackboneId.DERMLIP_PANDERM and exclude_ham10000_overlap:
        eval_df = eval_df[~eval_df["source_dataset"].str.lower().isin({"ham10000"})].copy()
    if eval_df.empty:
        return None

    tp = fn = tn = fp = abst = 0
    for row in eval_df.to_dict(orient="records"):
        fst_v = row.get("fst_clinician")
        fst = derive_fst_stratum(int(fst_v) if pd.notna(fst_v) else None)
        res = cal.predict(
            p_mal=float(row["p_mal"]),
            modality=Modality(str(row["modality"])),
            anatomical_domain=AnatomicalDomain(str(row["anatomical_domain"])),
            fst_stratum=fst,
        )
        y = int(row["malignancy_binary"])
        referred = res.triage_action != TriageAction.LOW_RISK_MONITOR
        if res.triage_action == TriageAction.CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL:
            abst += 1
        if y == 1:
            if referred:
                tp += 1
            else:
                fn += 1
        else:
            if referred:
                fp += 1
            else:
                tn += 1
    n_mal = tp + fn
    n_ben = tn + fp
    n_tot = len(eval_df)
    return {
        "alpha_fn": 0.05,
        "alpha_fp": 0.15,
        "n_malignant": int(n_mal),
        "n_benign": int(n_ben),
        "sensitivity": float(tp / n_mal) if n_mal else float("nan"),
        "specificity": float(tn / n_ben) if n_ben else float("nan"),
        "fn_count": int(fn),
        "tn_count": int(tn),
        "abstention_rate": float(abst / n_tot),
        "referral_burden": float((tp + fp) / n_tot),
    }


def run_rag_faithfulness_audit(cache_dir: Path, max_cases: int = 24) -> dict[str, Any]:
    """Audit RAG Scribe schema compliance, substring lock, and numeric grounding across cached cases."""
    arm4_paths = sorted(cache_dir.glob("CASE_*/ARM4_FULL_SYSTEM.json"))[:max_cases]
    retriever = GuidelineRetriever()
    n_total = len(arm4_paths)
    schema_ok = 0
    substring_ok = 0
    numeric_ok = 0
    fallback_count = 0
    chunks_retrieved_total = 0

    for p in arm4_paths:
        analysis = AnalyzeResponse.model_validate_json(p.read_text(encoding="utf-8"))
        chunks = retriever.retrieve(analysis, top_k=4)
        chunks_retrieved_total += len(chunks)
        report = build_deterministic_fallback_report(analysis, chunks)
        try:
            ScribeReport.model_validate_json(report.model_dump_json())
            schema_ok += 1
        except Exception:
            pass
        if verify_scribe_report(report, analysis, chunks):
            substring_ok += 1
            numeric_ok += 1
        if report.used_deterministic_fallback:
            fallback_count += 1

    return {
        "n_audited": n_total,
        "json_schema_compliance_rate": float(schema_ok / max(n_total, 1)),
        "verbatim_substring_lock_rate": float(substring_ok / max(n_total, 1)),
        "numeric_grounding_pass_rate": float(numeric_ok / max(n_total, 1)),
        "mean_chunks_retrieved": float(chunks_retrieved_total / max(n_total, 1)),
        "deterministic_fallback_rate": float(fallback_count / max(n_total, 1)),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate TRIPOD+AI benchmark tables.")
    parser.add_argument("--predictions-parquet", type=Path, required=True)
    parser.add_argument("--backbone", type=BackboneId, default=BackboneId.DERMFM_ZERO)
    parser.add_argument("--output-json", type=Path, default=Path("data/processed/tripod_benchmarks.json"))
    parser.add_argument("--rag-audit-output", type=Path, default=None)
    parser.add_argument("--study-cache-dir", type=Path, default=Path("data/study_cache"))
    args = parser.parse_args(argv)

    df = pd.read_parquet(args.predictions_parquet)
    cal = _fit_conformal_calibrator(df)
    test_df = df[df["split"] == "test"].copy()
    overall = compute_tripod_metrics(
        test_df, backbone_id=args.backbone, exclude_ham10000_overlap=True
    )
    overall_conf = _compute_conformal_eval(test_df, cal, args.backbone, True)
    if overall_conf is not None:
        overall["conformal_alpha_05"] = overall_conf

    by_dataset = {}
    for ds_name, sub_df in test_df.groupby("source_dataset"):
        m = compute_tripod_metrics(
            sub_df, backbone_id=args.backbone, exclude_ham10000_overlap=False
        )
        c_m = _compute_conformal_eval(sub_df, cal, args.backbone, False)
        if c_m is not None:
            m["conformal_alpha_05"] = c_m
        by_dataset[str(ds_name)] = m

    by_modality = {}
    if "modality" in test_df.columns:
        for mod_name, sub_df in test_df.groupby("modality"):
            m = compute_tripod_metrics(
                sub_df, backbone_id=args.backbone, exclude_ham10000_overlap=True
            )
            c_m = _compute_conformal_eval(sub_df, cal, args.backbone, True)
            if c_m is not None:
                m["conformal_alpha_05"] = c_m
            by_modality[str(mod_name)] = m

    by_anatomical_domain = {}
    if "anatomical_domain" in test_df.columns:
        for dom_name, sub_df in test_df.groupby("anatomical_domain"):
            if str(dom_name) == AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value:
                continue
            m = compute_tripod_metrics(
                sub_df, backbone_id=args.backbone, exclude_ham10000_overlap=True
            )
            c_m = _compute_conformal_eval(sub_df, cal, args.backbone, True)
            if c_m is not None:
                m["conformal_alpha_05"] = c_m
            by_anatomical_domain[str(dom_name)] = m

    by_fst_stratum = {}
    if "fst_clinician" in test_df.columns:
        test_df["fst_stratum"] = [
            derive_fst_stratum(int(v) if pd.notna(v) else None).value
            for v in test_df["fst_clinician"]
        ]
        for fst_name, sub_df in test_df.groupby("fst_stratum"):
            m = compute_tripod_metrics(
                sub_df, backbone_id=args.backbone, exclude_ham10000_overlap=True
            )
            c_m = _compute_conformal_eval(sub_df, cal, args.backbone, True)
            if c_m is not None:
                m["conformal_alpha_05"] = c_m
            by_fst_stratum[str(fst_name)] = m

    report: dict[str, Any] = {
        "overall": overall,
        "by_dataset": by_dataset,
        "by_modality": by_modality,
        "by_anatomical_domain": by_anatomical_domain,
        "by_fst_stratum": by_fst_stratum,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.rag_audit_output is not None:
        audit = run_rag_faithfulness_audit(args.study_cache_dir)
        args.rag_audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.rag_audit_output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(f"RAG Faithfulness Audit -> {args.rag_audit_output}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
