from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from backend.core.schemas import (
    AnatomicalDomain,
    FSTStratum,
    Modality,
    TIER_B_LODO_DATASETS,
    derive_fst_stratum,
)
from backend.services.conformal_referral import MondrianConformalCalibrator


def sweep_pareto_curve(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    alphas_fn: Optional[list[float]] = None,
    alpha_fp: float = 0.15,
    fst_stratified_dermoscopy_enabled: bool = False,
) -> pd.DataFrame:
    """Sweep alpha_fn to emit Subgroup Selective Risk vs. Referral Burden Pareto curves."""
    grid = alphas_fn or [round(0.01 * i, 2) for i in range(1, 21)]
    rows: list[dict[str, object]] = []

    def _extract_fields(frame: pd.DataFrame):
        mods = [Modality(str(m)) for m in frame["modality"]]
        doms = [AnatomicalDomain(str(d)) for d in frame["anatomical_domain"]]
        fsts = [
            derive_fst_stratum(int(v) if pd.notna(v) else None)
            for v in frame["fst_clinician"]
        ]
        return mods, doms, fsts

    cal_mods, cal_doms, cal_fsts = _extract_fields(cal_df)
    test_mods, test_doms, test_fsts = _extract_fields(test_df)

    for a_fn in grid:
        cal = MondrianConformalCalibrator(
            alpha_fn=a_fn,
            alpha_fp=alpha_fp,
            fst_stratified_dermoscopy_enabled=fst_stratified_dermoscopy_enabled,
        )
        cal.fit(
            p_mal=cal_df["p_mal"].to_numpy(),
            y_mal=cal_df["malignancy_binary"].to_numpy(),
            modalities=cal_mods,
            anatomical_domains=cal_doms,
            fst_strata=cal_fsts,
        )

        stratum_stats: dict[str, dict[str, int]] = {}
        for idx in range(len(test_df)):
            if test_doms[idx] == AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL:
                continue
            p_val = float(test_df["p_mal"].iloc[idx])
            y_val = int(test_df["malignancy_binary"].iloc[idx])
            res = cal.predict(p_val, test_mods[idx], test_doms[idx], test_fsts[idx])
            st = stratum_stats.setdefault(
                res.stratum_key,
                {"n_total": 0, "n_mal": 0, "n_fn": 0, "n_abstain": 0, "n_referred": 0},
            )
            st["n_total"] += 1
            if y_val == 1:
                st["n_mal"] += 1
                if "malignant" not in res.prediction_set:
                    st["n_fn"] += 1
            if res.triage_action.value == "CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL":
                st["n_abstain"] += 1
                st["n_referred"] += 1
            elif res.triage_action.value == "HIGH_RISK_BIOPSY_RECOMMENDED":
                st["n_referred"] += 1

        for key, st in sorted(stratum_stats.items()):
            rows.append(
                {
                    "alpha_fn": a_fn,
                    "alpha_fp": alpha_fp,
                    "stratum_key": key,
                    "n_test_total": st["n_total"],
                    "n_test_malignant": st["n_mal"],
                    "fn_miscoverage_rate": st["n_fn"] / max(st["n_mal"], 1),
                    "abstention_rate": st["n_abstain"] / max(st["n_total"], 1),
                    "referral_burden": st["n_referred"] / max(st["n_total"], 1),
                }
            )
    return pd.DataFrame(rows)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fit 8-bucket Label-Conditional Mondrian Conformal quantiles.")
    parser.add_argument("--predictions-parquet", type=Path, required=True)
    parser.add_argument("--output-quantiles", type=Path, default=Path("data/processed/conformal_quantiles.json"))
    parser.add_argument("--output-pareto", type=Path, default=Path("data/processed/conformal_pareto.csv"))
    parser.add_argument("--alpha-fn", type=float, default=0.05)
    parser.add_argument("--alpha-fp", type=float, default=0.15)
    args = parser.parse_args(argv)

    df = pd.read_parquet(args.predictions_parquet)
    df = df[df["biopsy_proven"] == True].copy()  # noqa: E712
    cal_df = df[df["split"] == "cal"].copy()
    test_df = df[df["split"] == "test"].copy()

    has_midas_cal = bool((cal_df["source_dataset"].str.lower() == "mra_midas").any())
    cal = MondrianConformalCalibrator(
        alpha_fn=args.alpha_fn,
        alpha_fp=args.alpha_fp,
        fst_stratified_dermoscopy_enabled=has_midas_cal,
    )
    cal.fit(
        p_mal=cal_df["p_mal"].to_numpy(),
        y_mal=cal_df["malignancy_binary"].to_numpy(),
        modalities=[Modality(str(m)) for m in cal_df["modality"]],
        anatomical_domains=[AnatomicalDomain(str(d)) for d in cal_df["anatomical_domain"]],
        fst_strata=[
            derive_fst_stratum(int(v) if pd.notna(v) else None) for v in cal_df["fst_clinician"]
        ],
    )

    # Apply 5-fold CV+ strictly on Tier B LODO cal cohorts where split yields n_cal_malignant < 19
    tier_b_cal_df = cal_df[cal_df["source_dataset"].str.lower().isin(TIER_B_LODO_DATASETS)].copy()
    if not tier_b_cal_df.empty:
        cal.fit_cross_conformal_cv_plus(
            p_mal=tier_b_cal_df["p_mal"].to_numpy(),
            y_mal=tier_b_cal_df["malignancy_binary"].to_numpy(),
            patient_uids=tier_b_cal_df["patient_uid"].astype(str).tolist(),
            modalities=[Modality(str(m)) for m in tier_b_cal_df["modality"]],
            anatomical_domains=[AnatomicalDomain(str(d)) for d in tier_b_cal_df["anatomical_domain"]],
            fst_strata=[
                derive_fst_stratum(int(v) if pd.notna(v) else None)
                for v in tier_b_cal_df["fst_clinician"]
            ],
            only_underpowered_below=19,
        )

    cal.save_json(args.output_quantiles)
    pareto_df = sweep_pareto_curve(
        cal_df,
        test_df,
        alpha_fp=args.alpha_fp,
        fst_stratified_dermoscopy_enabled=has_midas_cal,
    )
    args.output_pareto.parent.mkdir(parents=True, exist_ok=True)
    pareto_df.to_csv(args.output_pareto, index=False)
    print(f"Saved conformal quantiles -> {args.output_quantiles} and Pareto CSV -> {args.output_pareto}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
