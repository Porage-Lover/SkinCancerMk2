from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.core.schemas import AnatomicalDomain, TIER_B_LODO_DATASETS, derive_fst_stratum
from backend.services.shift_conformal import evaluate_wcp_on_target, run_online_aci_simulation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PAPER_STATS_PATH = PROCESSED_DIR / "paper_stats_verified.json"


def main() -> int:
    df = pd.read_parquet(PROCESSED_DIR / "predictions_dermfm_zero.parquet")
    bp = df[
        (df["biopsy_proven"] == True)  # noqa: E712
        & (df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value)
    ].copy()
    bp["fst_stratum"] = [
        derive_fst_stratum(int(v) if pd.notna(v) else None).value for v in bp["fst_clinician"]
    ]
    tier_a_cal = bp[
        (~bp["source_dataset"].str.lower().isin(TIER_B_LODO_DATASETS)) & (bp["split"] == "cal")
    ].reset_index(drop=True)
    tier_b_all = bp[bp["source_dataset"].str.lower().isin(TIER_B_LODO_DATASETS)].reset_index(drop=True)

    targets: dict[str, pd.DataFrame] = {
        "TIER_B_POOLED": tier_b_all,
        "MRA_MIDAS": tier_b_all[tier_b_all["source_dataset"] == "mra_midas"].reset_index(drop=True),
        "DDI": tier_b_all[tier_b_all["source_dataset"] == "ddi"].reset_index(drop=True),
        "DDI2": tier_b_all[tier_b_all["source_dataset"] == "ddi2"].reset_index(drop=True),
        "FST_IV_VI": tier_b_all[tier_b_all["fst_stratum"] == "FST_IV_VI"].reset_index(drop=True),
    }

    print(f"=== Phase 1: Label-Free WCP & Online ACI (Tier-A cal n={len(tier_a_cal)}) ===", flush=True)
    wcp_results: dict[str, Any] = {}
    for name, tdf in targets.items():
        res = evaluate_wcp_on_target(tier_a_cal, tdf, alpha_fn=0.05, alpha_fp=0.15, n_splits=5, seed=42)
        wcp_results[name] = res
        uw = res["unweighted_zero_shot"]
        wc = res["wcp_label_free"]
        print(
            f"  [WCP] {name:14s} (n={res['n_target']:4d}) dom_AUC={res['domain_clf_auroc']:.3f} "
            f"ESS={res['ess_source_all']:.0f} ({100*res['ess_ratio_all']:.1f}%) | "
            f"UW sens={100*uw['sensitivity']:.2f}% spec={100*uw['specificity']:.2f}% abst={100*uw['abstention_rate']:.1f}% | "
            f"WCP sens={100*wc['sensitivity']:.2f}% spec={100*wc['specificity']:.2f}% abst={100*wc['abstention_rate']:.1f}%",
            flush=True,
        )

    aci_results: dict[str, Any] = {}
    aci_feedback_results: dict[str, Any] = {}
    clip_bias_check: dict[str, Any] = {}
    for name, tdf in targets.items():
        aci_results[name] = {}
        for delay in (0, 10, 25):
            for gamma in (0.005, 0.01, 0.02):
                key = f"d{delay}_g{gamma}"
                res = run_online_aci_simulation(
                    tier_a_cal, tdf, alpha_fn=0.05, alpha_fp=0.15, gamma=gamma, delay=delay,
                    n_perms=20, seed=42, feedback_mode="oracle", clip_lower=-1.0, clip_upper=1.0,
                )
                aci_results[name][key] = res

        # Clinical selective-labeling regimes at primary clinic setting (d=10, gamma=0.01)
        fb_dict: dict[str, Any] = {
            "oracle": aci_results[name]["d10_g0.01"],
            "naive_selective": run_online_aci_simulation(
                tier_a_cal, tdf, alpha_fn=0.05, alpha_fp=0.15, gamma=0.01, delay=10,
                n_perms=20, seed=42, feedback_mode="naive_selective", clip_lower=-1.0, clip_upper=1.0,
            ),
        }
        for ar in (0.05, 0.10, 0.20):
            fb_dict[f"ipw_audit_{int(round(ar * 100))}pct"] = run_online_aci_simulation(
                tier_a_cal, tdf, alpha_fn=0.05, alpha_fp=0.15, gamma=0.01, delay=10,
                n_perms=20, seed=42, feedback_mode="ipw_audit", audit_rate=ar,
                clip_lower=-1.0, clip_upper=1.0,
            )
        aci_feedback_results[name] = fb_dict

        if name in ("TIER_B_POOLED", "MRA_MIDAS"):
            clip_bias_check[name] = {}
            for ar in (0.10, 0.20):
                ak = f"ipw_audit_{int(round(ar * 100))}pct"
                clipped = run_online_aci_simulation(
                    tier_a_cal, tdf, alpha_fn=0.05, alpha_fp=0.15, gamma=0.01, delay=10,
                    n_perms=20, seed=42, feedback_mode="ipw_audit", audit_rate=ar,
                    clip_lower=0.001, clip_upper=0.5,
                )
                uncl = fb_dict[ak]
                clip_bias_check[name][ak] = {
                    "clipped_0001_05_sens_mean": clipped["sensitivity_mean"],
                    "clipped_0001_05_sens_sd": clipped["sensitivity_sd"],
                    "clipped_0001_05_final_alpha_mean": clipped["final_alpha_mean"],
                    "unclipped_sens_mean": uncl["sensitivity_mean"],
                    "unclipped_sens_sd": uncl["sensitivity_sd"],
                    "unclipped_final_alpha_mean": uncl["final_alpha_mean"],
                    "sensitivity_recovery_pp": 100.0 * (uncl["sensitivity_mean"] - clipped["sensitivity_mean"]),
                }

        o = fb_dict["oracle"]
        nv = fb_dict["naive_selective"]
        ip10 = fb_dict["ipw_audit_10pct"]
        ip20 = fb_dict["ipw_audit_20pct"]
        print(
            f"  [ACI] {name:14s} oracle={100*o['sensitivity_mean']:.2f}±{100*o['sensitivity_sd']:.2f}%/"
            f"{100*o['specificity_mean']:.2f}% "
            f"| naive={100*nv['sensitivity_mean']:.2f}±{100*nv['sensitivity_sd']:.2f}%/"
            f"{100*nv['specificity_mean']:.2f}% (a={nv['final_alpha_mean']:.3f}) "
            f"| IPW10%={100*ip10['sensitivity_mean']:.2f}±{100*ip10['sensitivity_sd']:.2f}% "
            f"spec={100*ip10['specificity_mean']:.2f}% eff_sp={100*ip10['effective_specificity_mean']:.2f}% "
            f"eff_ref={100*ip10['effective_referral_mean']:.2f}% (aud={ip10['n_discharges_audited_mean']:.1f}) "
            f"| IPW20%={100*ip20['sensitivity_mean']:.2f}±{100*ip20['sensitivity_sd']:.2f}% "
            f"spec={100*ip20['specificity_mean']:.2f}% eff_sp={100*ip20['effective_specificity_mean']:.2f}% "
            f"eff_ref={100*ip20['effective_referral_mean']:.2f}% (aud={ip20['n_discharges_audited_mean']:.1f})",
            flush=True,
        )

    stats = json.loads(PAPER_STATS_PATH.read_text(encoding="utf-8"))
    stats["shift_conformal_adaptation"] = {
        "n_tier_a_cal": int(len(tier_a_cal)),
        "alpha_fn": 0.05,
        "alpha_fp": 0.15,
        "clip_lower": -1.0,
        "clip_upper": 1.0,
        "wcp_by_target": wcp_results,
        "online_aci_by_target": aci_results,
        "online_aci_feedback_regimes": aci_feedback_results,
        "clipped_vs_unclipped_bias_check": clip_bias_check,
        "recommended_aci_setting": "d10_g0.01",
    }
    PAPER_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved shift_conformal_adaptation to {PAPER_STATS_PATH.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
