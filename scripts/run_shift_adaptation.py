from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.core.schemas import AnatomicalDomain, TIER_B_LODO_DATASETS, derive_fst_stratum
from backend.services.shift_conformal import (
    evaluate_wcp_on_target,
    run_dr_aci_simulation,
    run_ess_gated_shift_controller,
    run_online_aci_simulation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PAPER_STATS_PATH = PROCESSED_DIR / "paper_stats_verified.json"


def main() -> int:
    # Unified Primary Model (M1 fix): Primary Equal-Logit probabilities (true raw-logit average, matched-749 T*)
    # paired with 512-dim DermFM-Zero fused representation z_joint for covariate-shift WCP domain classifiers.
    eq_path = PROCESSED_DIR / "predictions_equal_logit_m749.parquet"
    df = pd.read_parquet(eq_path if eq_path.exists() else PROCESSED_DIR / "predictions_dermfm_zero.parquet")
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

    # --- Internal Tier-A cross-dataset controller validation (ZERO Tier-B involvement) ---
    milk_cal = bp[
        (bp["source_dataset"].str.lower() == "milk10k") & (bp["split"] == "cal")
    ].reset_index(drop=True)
    derm7_eval = bp[
        (bp["source_dataset"].str.lower() == "derm7pt") & (bp["split"].isin(["cal", "test"]))
    ].reset_index(drop=True)
    print(
        f"\n=== Internal Tier-A Controller Validation: MILK10k cal (n={len(milk_cal)}) -> "
        f"Derm7pt cal+test (n={len(derm7_eval)}, n_mal={int(derm7_eval['malignancy_binary'].sum())}) ===",
        flush=True,
    )
    tier_a_wcp = evaluate_wcp_on_target(milk_cal, derm7_eval, alpha_fn=0.05, alpha_fp=0.15, n_splits=5, seed=42)
    tier_a_ipw10 = run_online_aci_simulation(
        milk_cal, derm7_eval, alpha_fn=0.05, alpha_fp=0.15, gamma=0.01, delay=10,
        n_perms=20, seed=42, feedback_mode="ipw_audit", audit_rate=0.10, clip_lower=-1.0, clip_upper=1.0,
    )
    tier_a_dr10_nobank = run_dr_aci_simulation(
        milk_cal, derm7_eval, alpha_fn=0.05, alpha_fp=0.15, alpha0=0.01, gamma=0.01,
        audit_rate=0.10, delay=10, n_perms=20, seed=42, variance_scale_step=True,
        use_online_target_bank=False,
    )
    tier_a_dr_bank: dict[str, Any] = {}
    for ar in (0.05, 0.10, 0.20):
        ak = f"dr_bank_{int(round(ar * 100))}pct"
        tier_a_dr_bank[ak] = run_dr_aci_simulation(
            milk_cal, derm7_eval, alpha_fn=0.05, alpha_fp=0.15, alpha0=0.01, gamma=0.01,
            audit_rate=ar, delay=10, n_perms=20, seed=42, variance_scale_step=True,
            use_online_target_bank=True, min_target_mal_for_bank=20,
        )
    milk_test = bp[
        (bp["source_dataset"].str.lower() == "milk10k") & (bp["split"] == "test")
    ].reset_index(drop=True)
    tier_a_high_ess_ctrl = evaluate_wcp_on_target(
        milk_cal, milk_test, alpha_fn=0.05, alpha_fp=0.15, n_splits=5, seed=42
    )
    print(
        f"  [Tier-A +Ctrl] MILK10k cal->test: dom_AUC={tier_a_high_ess_ctrl['domain_clf_auroc']:.3f} "
        f"ESS={tier_a_high_ess_ctrl['ess_source_all']:.1f} ({100*tier_a_high_ess_ctrl['ess_ratio_all']:.1f}%) "
        f"med_p_inf={tier_a_high_ess_ctrl['median_p_inf']:.4f} "
        f"WCP_abst={100*tier_a_high_ess_ctrl['wcp_label_free']['abstention_rate']:.2f}% "
        f"sens={100*tier_a_high_ess_ctrl['wcp_label_free']['sensitivity']:.2f}% "
        f"spec={100*tier_a_high_ess_ctrl['wcp_label_free']['specificity']:.2f}%",
        flush=True,
    )
    print(
        f"  [Tier-A Shift] MILK10k->derm7pt: dom_AUC={tier_a_wcp['domain_clf_auroc']:.3f} "
        f"ESS={tier_a_wcp['ess_source_all']:.1f} ({100*tier_a_wcp['ess_ratio_all']:.1f}%) "
        f"med_p_inf={tier_a_wcp['median_p_inf']:.4f} "
        f"WCP_abst={100*tier_a_wcp['wcp_label_free']['abstention_rate']:.2f}%",
        flush=True,
    )
    # Multi-modality Tier-A (n=1,099) p_inf gate controls (same source structure as Tier B)
    tier_a_test = bp[
        (~bp["source_dataset"].str.lower().isin(TIER_B_LODO_DATASETS)) & (bp["split"] == "test")
    ].reset_index(drop=True)
    tier_a_full_iid_ctrl = evaluate_wcp_on_target(
        tier_a_cal, tier_a_test, alpha_fn=0.05, alpha_fp=0.15, n_splits=5, seed=42
    )
    tier_a_cal_no_d7 = tier_a_cal[tier_a_cal["source_dataset"].str.lower() != "derm7pt"].reset_index(drop=True)
    tier_a_no_d7_to_d7 = evaluate_wcp_on_target(
        tier_a_cal_no_d7, derm7_eval, alpha_fn=0.05, alpha_fp=0.15, n_splits=5, seed=42
    )
    tier_a_cal_no_milk = tier_a_cal[tier_a_cal["source_dataset"].str.lower() != "milk10k"].reset_index(drop=True)
    milk_eval_all = bp[
        (bp["source_dataset"].str.lower() == "milk10k") & (bp["split"].isin(["cal", "test"]))
    ].reset_index(drop=True)
    tier_a_no_milk_to_milk = evaluate_wcp_on_target(
        tier_a_cal_no_milk, milk_eval_all, alpha_fn=0.05, alpha_fp=0.15, n_splits=5, seed=42
    )
    print(
        f"  [Multi-Mod Tier-A] cal({len(tier_a_cal)})->test({len(tier_a_test)}): "
        f"dom_AUC={tier_a_full_iid_ctrl['domain_clf_auroc']:.3f} "
        f"ESS={tier_a_full_iid_ctrl['ess_source_all']:.1f} ({100*tier_a_full_iid_ctrl['ess_ratio_all']:.1f}%) "
        f"med_p_inf={tier_a_full_iid_ctrl['median_p_inf']:.4f} "
        f"WCP_sens={100*tier_a_full_iid_ctrl['wcp_label_free']['sensitivity']:.2f}% "
        f"spec={100*tier_a_full_iid_ctrl['wcp_label_free']['specificity']:.2f}% "
        f"abst={100*tier_a_full_iid_ctrl['wcp_label_free']['abstention_rate']:.2f}%",
        flush=True,
    )
    print(
        f"  [Multi-Mod Tier-A] cal\\Derm7pt({len(tier_a_cal_no_d7)})->Derm7pt({len(derm7_eval)}): "
        f"dom_AUC={tier_a_no_d7_to_d7['domain_clf_auroc']:.3f} "
        f"ESS={tier_a_no_d7_to_d7['ess_source_all']:.1f} ({100*tier_a_no_d7_to_d7['ess_ratio_all']:.1f}%) "
        f"med_p_inf={tier_a_no_d7_to_d7['median_p_inf']:.4f} "
        f"WCP_abst={100*tier_a_no_d7_to_d7['wcp_label_free']['abstention_rate']:.2f}%",
        flush=True,
    )
    print(
        f"  [Multi-Mod Tier-A] cal\\MILK10k({len(tier_a_cal_no_milk)})->MILK10k({len(milk_eval_all)}): "
        f"dom_AUC={tier_a_no_milk_to_milk['domain_clf_auroc']:.3f} "
        f"ESS={tier_a_no_milk_to_milk['ess_source_all']:.1f} ({100*tier_a_no_milk_to_milk['ess_ratio_all']:.1f}%) "
        f"med_p_inf={tier_a_no_milk_to_milk['median_p_inf']:.4f} "
        f"WCP_abst={100*tier_a_no_milk_to_milk['wcp_label_free']['abstention_rate']:.2f}%",
        flush=True,
    )
    tier_a_shifted_gate_checks: dict[str, Any] = {
        "derm7pt": tier_a_wcp,
        "multimod_tier_a_cal_to_test": tier_a_full_iid_ctrl,
        "multimod_tier_a_minus_derm7pt_to_derm7pt": tier_a_no_d7_to_d7,
        "multimod_tier_a_minus_milk10k_to_milk10k": tier_a_no_milk_to_milk,
    }
    tier_a_val: dict[str, Any] = {
        "source_cohort": "milk10k_cal",
        "n_source": int(len(milk_cal)),
        "target_cohort": "derm7pt_cal_test",
        "n_target": int(len(derm7_eval)),
        "n_target_mal": int(derm7_eval["malignancy_binary"].sum()),
        "wcp": tier_a_wcp,
        "tier_a_shifted_gate_checks": tier_a_shifted_gate_checks,
        "high_ess_positive_control_milk10k_test": tier_a_high_ess_ctrl,
        "ipw_10pct_std": tier_a_ipw10,
        "dr_10pct_no_bank": tier_a_dr10_nobank,
        **tier_a_dr_bank,
    }
    print(
        f"  [Tier-A] IPW10 std      : sens={100*tier_a_ipw10['sensitivity_mean']:.2f}±{100*tier_a_ipw10['sensitivity_sd']:.2f}% "
        f"eff_spec={100*tier_a_ipw10['effective_specificity_mean']:.2f}% eff_ref={100*tier_a_ipw10['effective_referral_mean']:.2f}%",
        flush=True,
    )
    print(
        f"  [Tier-A] DR10 no-bank   : sens={100*tier_a_dr10_nobank['sensitivity_mean']:.2f}±{100*tier_a_dr10_nobank['sensitivity_sd']:.2f}% "
        f"eff_spec={100*tier_a_dr10_nobank['effective_specificity_mean']:.2f}% eff_ref={100*tier_a_dr10_nobank['effective_referral_mean']:.2f}% "
        f"max_frz={tier_a_dr10_nobank['max_consecutive_freeze_mean']:.1f}",
        flush=True,
    )
    for ak, res_a in tier_a_dr_bank.items():
        print(
            f"  [Tier-A] {ak:15s}: sens={100*res_a['sensitivity_mean']:.2f}±{100*res_a['sensitivity_sd']:.2f}% "
            f"eff_spec={100*res_a['effective_specificity_mean']:.2f}% eff_ref={100*res_a['effective_referral_mean']:.2f}% "
            f"max_frz={res_a['max_consecutive_freeze_mean']:.1f}",
            flush=True,
        )

    # --- Parameter-free Tibshirani p_inf-gated WCP + Vovk-guarded DR-ACI+Bank on Tier-B targets ---
    print(
        "\n=== p_inf-Gated WCP + Vovk-Guarded DR-ACI+Bank (parameter-free gate: median p_inf_all <= alpha_fn) ===",
        flush=True,
    )
    eg_dr_results: dict[str, Any] = {}
    for name, tdf in targets.items():
        eg_dr_results[name] = {
            "routed": {},
            "dr_aci_bank_standalone": {},
            "dr_aci_no_bank_10pct": run_dr_aci_simulation(
                tier_a_cal, tdf, alpha_fn=0.05, alpha_fp=0.15, alpha0=0.01, gamma=0.01,
                audit_rate=0.10, delay=10, n_perms=20, seed=42, variance_scale_step=True,
                use_online_target_bank=False,
            ),
        }
        uw = wcp_results[name]["unweighted_zero_shot"]
        wc = wcp_results[name]["wcp_label_free"]
        ip10 = aci_feedback_results[name]["ipw_audit_10pct"]
        print(f"\n  [{name}] (n={len(tdf)}, dom_AUC={wcp_results[name]['domain_clf_auroc']:.3f}, ESS={wcp_results[name]['ess_source_all']:.1f} [{100*wcp_results[name]['ess_ratio_all']:.1f}%])", flush=True)
        print(
            f"    {'UW zero-shot':22s} {'STATIC':14s} sens={100*uw['sensitivity']:6.2f}%          "
            f"eff_spec={100*uw['specificity']:6.2f}% eff_ref={100*uw['referral_burden']:6.2f}% aud=  0.0 max_frz=  0.0",
            flush=True,
        )
        print(
            f"    {'WCP zero-label':22s} {'STATIC':14s} sens={100*wc['sensitivity']:6.2f}%          "
            f"eff_spec={100*wc['specificity']:6.2f}% eff_ref={100*wc['referral_burden']:6.2f}% aud=  0.0 max_frz=  0.0",
            flush=True,
        )
        print(
            f"    {'IPW-10% (prev)':22s} {'IPW_AUDIT':14s} sens={100*ip10['sensitivity_mean']:6.2f}±{100*ip10['sensitivity_sd']:5.2f}% "
            f"eff_spec={100*ip10['effective_specificity_mean']:6.2f}% eff_ref={100*ip10['effective_referral_mean']:6.2f}% "
            f"aud={ip10['n_discharges_audited_mean']:5.1f} max_frz=  N/A",
            flush=True,
        )
        for ar in (0.05, 0.10, 0.20):
            ak = f"audit_{int(round(ar * 100))}pct"
            eg_res = run_ess_gated_shift_controller(
                tier_a_cal, tdf, alpha_fn=0.05, alpha_fp=0.15,
                ess_ratio_threshold=0.10, ess_count_threshold=100.0, wcp_max_abstention_threshold=0.85,
                alpha0=0.01, gamma=0.01, audit_rate=ar, delay=10, n_perms=20, seed=42,
                wcp_result=wcp_results[name],
            )
            eg_dr_results[name]["routed"][ak] = eg_res
            if eg_res["routed_method"] == "DR_ACI_BANK":
                eg_dr_results[name]["dr_aci_bank_standalone"][ak] = eg_res["details"]
            else:
                eg_dr_results[name]["dr_aci_bank_standalone"][ak] = run_dr_aci_simulation(
                    tier_a_cal, tdf, alpha_fn=0.05, alpha_fp=0.15, alpha0=0.01, gamma=0.01,
                    audit_rate=ar, delay=10, n_perms=20, seed=42, variance_scale_step=True,
                    use_online_target_bank=True, min_target_mal_for_bank=20,
                )
            print(
                f"    {'EG-DR-ACI ' + str(int(round(ar * 100))) + '%':22s} {eg_res['routed_method']:14s} "
                f"sens={100*eg_res['sensitivity_mean']:6.2f}±{100*eg_res['sensitivity_sd']:5.2f}% "
                f"eff_spec={100*eg_res['effective_specificity_mean']:6.2f}% eff_ref={100*eg_res['effective_referral_mean']:6.2f}% "
                f"aud={eg_res['n_discharges_audited_mean']:5.1f} max_frz={eg_res['max_consecutive_freeze_mean']:5.1f}",
                flush=True,
            )

    # --- Component ablation on TIER_B_POOLED, DDI, DDI2 (audit_rate=0.10, delay=10, n_perms=20) ---
    print("\n=== Component Ablation (10% audit, d=10, n_perms=20) ===", flush=True)
    comp_ablation: dict[str, Any] = {}
    for name in ("TIER_B_POOLED", "DDI", "DDI2"):
        tdf = targets[name]
        ab = {
            "ipw_baseline_a005": aci_feedback_results[name]["ipw_audit_10pct"],
            "ipw_baseline_a001": run_online_aci_simulation(
                tier_a_cal, tdf, alpha_fn=0.05, alpha_fp=0.15, gamma=0.01, delay=10,
                n_perms=20, seed=42, feedback_mode="ipw_audit", audit_rate=0.10,
                clip_lower=-1.0, clip_upper=1.0, alpha0=0.01,
            ),
            "aipw_only_a005": run_dr_aci_simulation(
                tier_a_cal, tdf, alpha0=0.05, gamma=0.01, audit_rate=0.10, delay=10,
                n_perms=20, seed=42, variance_scale_step=False, use_online_target_bank=False,
            ),
            "aipw_sqrt_a005": run_dr_aci_simulation(
                tier_a_cal, tdf, alpha0=0.05, gamma=0.01, audit_rate=0.10, delay=10,
                n_perms=20, seed=42, variance_scale_step=True, use_online_target_bank=False,
            ),
            "aipw_sqrt_bank_a005": run_dr_aci_simulation(
                tier_a_cal, tdf, alpha0=0.05, gamma=0.01, audit_rate=0.10, delay=10,
                n_perms=20, seed=42, variance_scale_step=True, use_online_target_bank=True,
                require_non_degenerate_bank=True,
            ),
            "aipw_sqrt_a001_nobank": eg_dr_results[name]["dr_aci_no_bank_10pct"],
            "full_dr_bank_unguarded_a001": run_dr_aci_simulation(
                tier_a_cal, tdf, alpha0=0.01, gamma=0.01, audit_rate=0.10, delay=10,
                n_perms=20, seed=42, variance_scale_step=True, use_online_target_bank=True,
                require_non_degenerate_bank=False,
            ),
            "full_dr_bank_a001": eg_dr_results[name]["dr_aci_bank_standalone"]["audit_10pct"],
        }
        comp_ablation[name] = ab
        print(f"  [{name}]", flush=True)
        for ak, av in ab.items():
            frz_a = f"{av['max_consecutive_freeze_mean']:5.1f}" if "max_consecutive_freeze_mean" in av else "  N/A"
            frz_q = f"{av['q1_max_consecutive_freeze_mean']:5.1f}" if "q1_max_consecutive_freeze_mean" in av else "  N/A"
            print(
                f"    {ak:22s}: sens={100*av['sensitivity_mean']:6.2f}±{100*av['sensitivity_sd']:4.2f}% "
                f"eff_sp={100*av['effective_specificity_mean']:5.2f}% a_frz={frz_a} q1_frz={frz_q} "
                f"({100*av.get('q1_freeze_frac_mean', 0.0):4.1f}%)",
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
        "tier_a_internal_controller_validation": tier_a_val,
        "ess_gated_dr_aci_by_target": eg_dr_results,
        "eg_dr_aci_component_ablation_10pct": comp_ablation,
        "eg_dr_aci_config": {
            "ess_ratio_threshold": 0.10,
            "ess_count_threshold": 100.0,
            "wcp_max_abstention_threshold": 0.85,
            "alpha0": 0.01,
            "gamma": 0.01,
            "variance_scale_step": True,
            "use_online_target_bank": True,
            "require_non_degenerate_bank": True,
            "min_target_mal_for_bank": 20,
            "delay": 10,
            "n_perms": 20,
        },
        "recommended_aci_setting": "d10_g0.01",
    }
    PAPER_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved shift_conformal_adaptation to {PAPER_STATS_PATH.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
