from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = PROJECT_ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
WEIGHTS_DIR = PROJECT_ROOT / "data" / "weights"
STUDY_CACHE_DIR = PROJECT_ROOT / "data" / "study_cache"


def _word_count(text: str) -> int:
    cleaned = re.sub(r"[`*_#]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return len(cleaned.split()) if cleaned else 0


def _extract_md_section(md_text: str, heading: str, next_headings: list[str]) -> str:
    pat = re.compile(rf"^##\s+{re.escape(heading)}\s*$", re.MULTILINE)
    m = pat.search(md_text)
    if not m:
        return ""
    start = m.end()
    end = len(md_text)
    for nh in next_headings:
        np_pat = re.compile(rf"^##\s+{re.escape(nh)}\s*$", re.MULTILINE)
        nm = np_pat.search(md_text, pos=start)
        if nm:
            end = min(end, nm.start())
    body = re.sub(r"\n---\s*$", "", md_text[start:end].strip())
    return body.strip()


def _extract_tex_between(tex_text: str, start_pat: str, end_pat: str) -> str:
    m = re.search(start_pat + r"(.*?)" + end_pat, tex_text, re.DOTALL)
    return m.group(1) if m else ""


def _build_expected_checks(stats: dict[str, Any]) -> list[tuple[str, str]]:
    """Return (label, exact_formatted_substring) derived strictly from paper_stats_verified.json."""
    checks: list[tuple[str, str]] = []
    da = stats["dataset_accounting"]
    tr = da["total_raw"]
    checks.extend([
        ("raw_total_rows", f"{da['raw_total_rows']:,}"),
        ("clean_eval_total_rows", f"{da['clean_eval_total_rows']:,}"),
        ("raw_total_patients", f"{tr['n_patients']:,}"),
        ("raw_biopsy_proven", f"{tr['n_biopsy_proven']:,}"),
        ("raw_biopsy_pct", f"{tr['biopsy_proven_pct']:.1f}%"),
        ("raw_malignant", f"{tr['n_malignant']:,}"),
        ("raw_malignant_pct", f"{tr['malignant_pct']:.1f}%"),
        ("pretraining_overlaps_stems", str(da["overlap_stems_loaded"])),
        ("oos_excluded_from_test", str(da["oos_excluded_from_test"])),
        ("ddi_unk_fst", "241"),
    ])

    # Table 1: 3 backbones × 3 cohorts
    for b, label in [
        ("dermfm_zero", "DermFM-Zero"),
        ("dermlip_panderm", "DermLIP-PanDerm"),
        ("dinov2_vitb14", "DINOv2"),
    ]:
        for ck, obj in [
            ("OVERALL", stats["backbones"][b]["overall"]),
            ("FST_IV_VI", stats["backbones"][b]["by_fst_stratum"]["FST_IV_VI"]),
            ("ACRAL", stats["backbones"][b]["by_anatomical_domain"]["ACRAL_GLABROUS"]),
        ]:
            cal = obj["calibration"]
            cf = obj["conformal_alpha_05"]
            prefix = f"{label}_{ck}"
            checks.extend([
                (f"{prefix}_auroc_4", f"{obj['auroc']:.4f}"),
                (f"{prefix}_auprc_4", f"{obj['auprc']:.4f}"),
                (f"{prefix}_slope_3", f"{cal['slope']:.3f}"),
                (f"{prefix}_citl_3", f"{cal['citl']:.3f}".replace("-", "−")),
                (f"{prefix}_oe_3", f"{cal['oe_ratio']:.3f}"),
                (f"{prefix}_sens_2", f"{100*cf['sensitivity']:.2f}"),
                (f"{prefix}_spec_2", f"{100*cf['specificity']:.2f}"),
                (f"{prefix}_fn", str(cf["fn"])),
                (f"{prefix}_tn", str(cf["tn"])),
                (f"{prefix}_abst_2", f"{100*cf['abstention_rate']:.2f}"),
            ])

    # Zero-shot conformal transfer & low-shot adaptation
    tb = stats["tier_b_conformal_transfer_and_adaptation"]
    zs = tb["zero_shot_tier_a_only"]
    ls = tb["low_shot_adaptation_curve"]
    checks.extend([
        ("zs_pooled_sens", f"{100*zs['TIER_B_POOLED']['sensitivity']:.2f}%"),
        ("zs_mra_sens", f"{100*zs['MRA_MIDAS']['sensitivity']:.2f}%"),
        ("zs_ddi2_sens", f"{100*zs['DDI2']['sensitivity']:.2f}%"),
        ("zs_ddi_sens", f"{100*zs['DDI']['sensitivity']:.2f}%"),
        ("zs_fst_abst", f"{100*zs['FST_IV_VI']['abstention_rate']:.2f}%"),
        ("ls_mra100_sens", f"{100*ls['100']['cohorts']['MRA_MIDAS']['sensitivity_mean']:.1f}%"),
        ("ls_mra50p_sens", f"{100*ls['50pct']['cohorts']['MRA_MIDAS']['sensitivity_mean']:.1f}%"),
        ("ls_fst50p_spec", f"{100*ls['50pct']['cohorts']['FST_IV_VI']['specificity_mean']:.1f}%"),
        ("ls_50p_mean_n", f"{int(round(ls['50pct']['mean_actual_n_cal'])):,}"),
    ])

    # Legacy nested 120-case Gemini score granularity checks (canonical DermFM-Zero 0.7794 checked via VLM-500 below)
    vf = stats["vlm_fair_benchmark_120"]
    vov = vf["cohorts"]["OVERALL"]
    cfg = vf["conformal_wrapped_gemini_3_5_flash_global_cvplus"]["OVERALL"]
    gr_fl = vf["score_granularity_diagnostics"]["gemini_3_5_flash"]
    checks.extend([
        ("vlm_ov_fl_auroc", f"{vov['gemini_3_5_flash']['auroc']:.4f}"),
        ("vlm_ov_lt_auroc", f"{vov['gemini_3_5_flash_lite']['auroc']:.4f}"),
        ("vlm_cfg_abst", f"{100*cfg['abstention_rate']:.1f}%"),
        ("vlm_fl_unique", str(gr_fl["n_unique_scores"])),
        ("vlm_fl_max_tie", str(gr_fl["largest_tie_group_size"])),
    ])

    # Ensemble-aligned Prevalence-Adjusted DCA (val_logistic_stack, val_n=749)
    edca = stats["multi_backbone_ensemble"]["prevalence_adjusted_dca_ensemble"]["prevalences"]
    checks.extend([
        ("edca_2p_05_conf", f"{edca['2pct']['key_thresholds']['0.05']['conformal']:.4f}".replace("-", "−")),
        ("edca_2p_05_bayes", f"{edca['2pct']['key_thresholds']['0.05']['bayes_continuous']:.4f}"),
        ("edca_5p_05_conf", f"{edca['5pct']['key_thresholds']['0.05']['conformal']:.4f}"),
        ("edca_10p_10_conf", f"{edca['10pct']['key_thresholds']['0.10']['conformal']:.4f}"),
        ("edca_10p_10_bayes", f"{edca['10pct']['key_thresholds']['0.10']['bayes_continuous']:.4f}"),
        ("edca_20p_20_conf", f"{edca['20pct']['key_thresholds']['0.20']['conformal']:.4f}"),
        ("edca_20p_20_bayes", f"{edca['20pct']['key_thresholds']['0.20']['bayes_continuous']:.4f}"),
        ("edca_raw_10_conf", f"{edca['raw_52pct']['key_thresholds']['0.10']['conformal']:.4f}"),
    ])

    # Retrained 7-attr MONET MLP
    pm = stats["pipeline_module_audits"]
    mr = pm["monet_artifact_mlp_retrained"]
    checks.extend([
        ("monet_ret_macro_auroc", f"{mr['macro_auroc_7attr']:.4f}"),
        ("monet_ret_macro_r", f"{mr['macro_pearson_r_7attr']:.4f}"),
        ("monet_ret_gel_3", f"{mr['milk10k_attributes']['gel_water_drop']['auroc_bin05']:.3f}"),
        ("monet_ret_ink_3", f"{mr['milk10k_attributes']['pen_ink']['auroc_bin05']:.3f}"),
        ("monet_ddi2_ink_auroc", f"{mr['ddi2_zero_shot_pen_ink']['auroc_bin05']:.4f}"),
        ("monet_milk_warn45", f"{100*mr['warning_rates']['milk10k']['warn_rate_ge_045']:.1f}%"),
        ("monet_ddi_warn45", f"{100*mr['warning_rates']['ddi']['warn_rate_ge_045']:.1f}%"),
        ("monet_ddi2_warn45", f"{100*mr['warning_rates']['ddi2']['warn_rate_ge_045']:.1f}%"),
    ])

    # MedSAM QC end-to-end + val-calibrated gate
    mq = pm["medsam_qc_gate"]
    me = pm["medsam_qc_gate_extended"]
    de = me["default_gate_end_to_end"]
    vc = me["val_calibrated_gate"]
    checks.extend([
        ("medsam_def_pass_n", f"{de['qc_pass']['n']:,}"),
        ("medsam_def_pass_auroc", f"{de['qc_pass']['auroc']:.4f}"),
        ("medsam_def_rej_mal", str(de["qc_reject"]["n_mal"])),
        ("medsam_def_rej_auroc", f"{de['qc_reject']['auroc']:.4f}"),
        ("medsam_def_gt95", str(de["invalid_roi_decomposition"]["mask_area_gt_095_closeup"])),
        ("medsam_def_lt005", str(de["invalid_roi_decomposition"]["mask_area_lt_0005_empty_or_tiny"])),
        ("medsam_def_fisher_p", f"{mq['fst_parity_fisher_exact_p']:.4f}"),
        ("medsam_vcal_pass_pct", f"{100*vc['OVERALL']['pass_rate']:.2f}%"),
        ("medsam_vcal_bald_pct", f"{100*vc['BALD']['pass_rate']:.2f}%"),
        ("medsam_vcal_fst13_pct", f"{100*vc['FST_I_III']['pass_rate']:.2f}%"),
        ("medsam_vcal_fst46_pct", f"{100*vc['FST_IV_VI']['pass_rate']:.2f}%"),
        ("medsam_vcal_fisher_p", f"{vc['fst_parity_fisher_exact_p']:.4f}"),
        ("medsam_vcal_pass_auroc", f"{vc['qc_pass']['auroc']:.4f}"),
        ("medsam_vcal_rej_auroc", f"{vc['qc_reject']['auroc']:.4f}"),
    ])

    # Concept heads & FAISS
    d7 = pm["concept_heads"]["derm7pt"]
    br = pm["concept_heads"]["braaff"]
    fr = pm["faiss_phenotype_retrieval"]
    checks.extend([
        ("derm7pt_macro_auroc", f"{d7['macro_auroc']:.4f}"),
        ("braaff_macro_auroc", f"{br['macro_auroc_bin05']:.4f}"),
        ("faiss_ov_insuff", f"{100*fr['OVERALL']['insufficient_rate']:.2f}%"),
        ("faiss_ov_p3", f"{fr['OVERALL']['precision_at_3_concordance']:.3f}"),
        ("faiss_ov_acc", f"{fr['OVERALL']['majority_vote_accuracy']:.3f}"),
        ("faiss_fst46_insuff", f"{100*fr['FST_IV_VI']['insufficient_rate']:.2f}%"),
    ])

    # RAG retrieval relevance + live Llama 3.1 audit
    rr = stats["rag_retrieval_relevance_audit"]
    qo = rr["query_to_guideline"]["OVERALL"]
    go = rr["ground_truth_biopsy_to_guideline"]["OVERALL"]
    rag = stats["rag_faithfulness_audit_120"]
    checks.extend([
        ("rag_q_recall4", f"{100*qo['recall_at_4']:.1f}%"),
        ("rag_q_prec4", f"{100*qo['precision_at_4']:.1f}%"),
        ("rag_q_mrr4", f"{qo['mrr_at_4']:.3f}"),
        ("rag_gt_recall4", f"{100*go['recall_at_4']:.1f}%"),
        ("rag_gt_prec4", f"{100*go['precision_at_4']:.1f}%"),
        ("rag_gt_mrr4", f"{go['mrr_at_4']:.3f}"),
        ("rag_1st_schema_pct", f"{100*rag['first_pass_json_schema_compliance_rate']:.2f}%"),
        ("rag_1st_sub_pct", f"{100*rag['first_pass_verbatim_substring_pass_rate']:.2f}%"),
        ("rag_interception_pct", f"{100*rag['verifier_interception_fallback_rate']:.2f}%"),
    ])

    # Phase 1: WCP & Online ACI feedback regimes (oracle, naive_selective, ipw_audit)
    sc = stats["shift_conformal_adaptation"]
    wm = sc["wcp_by_target"]["MRA_MIDAS"]
    wp = sc["wcp_by_target"]["TIER_B_POOLED"]
    wd = sc["wcp_by_target"]["DDI"]
    wd2 = sc["wcp_by_target"]["DDI2"]
    am = sc["online_aci_by_target"]["MRA_MIDAS"]["d10_g0.01"]
    ap = sc["online_aci_by_target"]["TIER_B_POOLED"]["d10_g0.01"]
    ad = sc["online_aci_by_target"]["DDI"]["d10_g0.01"]
    ad2 = sc["online_aci_by_target"]["DDI2"]["d10_g0.01"]
    fb_p = sc["online_aci_feedback_regimes"]["TIER_B_POOLED"]
    fb_m = sc["online_aci_feedback_regimes"]["MRA_MIDAS"]
    fb_d = sc["online_aci_feedback_regimes"]["DDI"]
    fb_d2 = sc["online_aci_feedback_regimes"]["DDI2"]
    checks.extend([
        ("wcp_pooled_sens", f"{100*wp['wcp_label_free']['sensitivity']:.2f}%"),
        ("wcp_pooled_spec", f"{100*wp['wcp_label_free']['specificity']:.2f}%"),
        ("wcp_pooled_abst", f"{100*wp['wcp_label_free']['abstention_rate']:.2f}%"),
        ("wcp_mra_sens", f"{100*wm['wcp_label_free']['sensitivity']:.2f}%"),
        ("wcp_mra_spec", f"{100*wm['wcp_label_free']['specificity']:.2f}%"),
        ("wcp_mra_ess", f"{wm['ess_source_all']:.1f}"),
        ("wcp_ddi_dom_auc", f"{wd['domain_clf_auroc']:.3f}"),
        ("wcp_ddi2_ess", f"{wd2['ess_source_all']:.1f}"),
        ("aci_mra_sens", f"{100*am['sensitivity_mean']:.2f}"),
        ("aci_mra_spec", f"{100*am['specificity_mean']:.2f}"),
        ("aci_pooled_sens", f"{100*ap['sensitivity_mean']:.2f}"),
        ("aci_pooled_spec", f"{100*ap['specificity_mean']:.2f}"),
        ("aci_ddi_sens", f"{100*ad['sensitivity_mean']:.2f}"),
        ("aci_ddi2_sens", f"{100*ad2['sensitivity_mean']:.2f}"),
        ("aci_naive_pooled_sens", f"{100*fb_p['naive_selective']['sensitivity_mean']:.2f}"),
        ("aci_naive_mra_sens", f"{100*fb_m['naive_selective']['sensitivity_mean']:.2f}"),
        ("aci_naive_ddi_sens", f"{100*fb_d['naive_selective']['sensitivity_mean']:.2f}"),
        ("aci_naive_ddi2_sens", f"{100*fb_d2['naive_selective']['sensitivity_mean']:.2f}"),
        ("aci_ipw10_pooled_sens", f"{100*fb_p['ipw_audit_10pct']['sensitivity_mean']:.2f}"),
        ("aci_ipw20_pooled_sens", f"{100*fb_p['ipw_audit_20pct']['sensitivity_mean']:.2f}"),
        ("aci_ipw10_mra_sens", f"{100*fb_m['ipw_audit_10pct']['sensitivity_mean']:.2f}"),
        ("aci_ipw20_mra_sens", f"{100*fb_m['ipw_audit_20pct']['sensitivity_mean']:.2f}"),
        ("aci_ipw10_mra_aud", f"{fb_m['ipw_audit_10pct']['n_discharges_audited_mean']:.1f}"),
        ("aci_ipw10_pooled_eff_sp", f"{100*fb_p['ipw_audit_10pct']['effective_specificity_mean']:.2f}"),
        ("aci_ipw20_pooled_eff_sp", f"{100*fb_p['ipw_audit_20pct']['effective_specificity_mean']:.2f}"),
        ("aci_ipw10_pooled_eff_ref", f"{100*fb_p['ipw_audit_10pct']['effective_referral_mean']:.2f}"),
        ("aci_ipw10_mra_eff_sp", f"{100*fb_m['ipw_audit_10pct']['effective_specificity_mean']:.2f}"),
        ("aci_ipw20_mra_eff_sp", f"{100*fb_m['ipw_audit_20pct']['effective_specificity_mean']:.2f}"),
        ("aci_ipw10_mra_eff_ref", f"{100*fb_m['ipw_audit_10pct']['effective_referral_mean']:.2f}"),
        ("aci_ipw10_ddi_eff_sp", f"{100*fb_d['ipw_audit_10pct']['effective_specificity_mean']:.2f}"),
        ("aci_ipw20_ddi_eff_sp", f"{100*fb_d['ipw_audit_20pct']['effective_specificity_mean']:.2f}"),
        ("aci_ipw10_ddi2_eff_sp", f"{100*fb_d2['ipw_audit_10pct']['effective_specificity_mean']:.2f}"),
        ("aci_ipw20_ddi2_eff_sp", f"{100*fb_d2['ipw_audit_20pct']['effective_specificity_mean']:.2f}"),
        ("aci_clip_rec_pooled_10", f"+{sc['clipped_vs_unclipped_bias_check']['TIER_B_POOLED']['ipw_audit_10pct']['sensitivity_recovery_pp']:.2f}"),
        ("aci_clip_rec_mra_10", f"+{sc['clipped_vs_unclipped_bias_check']['MRA_MIDAS']['ipw_audit_10pct']['sensitivity_recovery_pp']:.2f}"),
    ])

    # Phase 2: Multi-backbone ensemble + clinical specialist blend
    em = stats["multi_backbone_ensemble"]["methods"]
    for mk, lbl in [
        ("equal_logit_avg", "eq"),
        ("val_logistic_stack", "stk"),
        ("clin_spec_blend", "cs"),
    ]:
        ov = em[mk]["OVERALL"]
        fst = em[mk]["FST_IV_VI"]
        acr = em[mk]["ACRAL_GLABROUS"]
        checks.extend([
            (f"ens_{lbl}_ov_auc", f"{ov['auroc']:.4f}"),
            (f"ens_{lbl}_ov_auprc", f"{ov['auprc']:.4f}"),
            (f"ens_{lbl}_fst_auc", f"{fst['auroc']:.4f}"),
            (f"ens_{lbl}_fst_spec", f"{100*fst['conformal_50pct_site_cal']['specificity']:.2f}"),
            (f"ens_{lbl}_acr_spec", f"{100*acr['conformal_50pct_site_cal']['specificity']:.2f}"),
        ])
    checks.append(("ens_val_stack_auc", f"{stats['multi_backbone_ensemble']['val_aurocs']['val_logistic_stack']:.4f}"))

    # Phase 3: Powered multi-vendor medical VLM-500 (MedGemma-4B-IT + Qwen2.5-VL-7B/3B) + nested 120
    vm = stats["vlm500_benchmark"]
    c500 = vm["cohorts_500"]
    checks.extend([
        ("v500_ov_ens_auc", f"{c500['OVERALL_500']['p_mal_ensemble']['auroc']:.4f}"),
        ("v500_ov_dz_auc", f"{c500['OVERALL_500']['p_mal_dermfm_zero']['auroc']:.4f}"),
        ("v500_ov_mg_lp_auc", f"{c500['OVERALL_500']['medgemma_4b_it_logprob']['auroc']:.4f}"),
        ("v500_ov_mg_vb_auc", f"{c500['OVERALL_500']['medgemma_4b_it_verbal']['auroc']:.4f}"),
        ("v500_ov_mg_lp_abst", f"{100*c500['OVERALL_500']['medgemma_4b_it_logprob']['cvplus_global']['abstention_rate']:.1f}%"),
        ("v500_ov_mg_vb_abst", f"{100*c500['OVERALL_500']['medgemma_4b_it_verbal']['cvplus_global']['abstention_rate']:.1f}%"),
        ("v500_ov_q7_lp_auc", f"{c500['OVERALL_500']['qwen2_5_vl_7b_logprob']['auroc']:.4f}"),
        ("v500_ov_q7_vb_auc", f"{c500['OVERALL_500']['qwen2_5_vl_7b_verbal']['auroc']:.4f}"),
        ("v500_ov_q3_lp_auc", f"{c500['OVERALL_500']['qwen2_5_vl_3b_instruct_logprob']['auroc']:.4f}"),
        ("v500_ov_q3_vb_auc", f"{c500['OVERALL_500']['qwen2_5_vl_3b_instruct_verbal']['auroc']:.4f}"),
        ("v500_fst_ens_auc", f"{c500['FST_IV_VI_218']['p_mal_ensemble']['auroc']:.4f}"),
        ("v500_fst_mg_vb_auc", f"{c500['FST_IV_VI_218']['medgemma_4b_it_verbal']['auroc']:.4f}"),
        ("v500_fst_q7_lp_auc", f"{c500['FST_IV_VI_218']['qwen2_5_vl_7b_logprob']['auroc']:.4f}"),
        ("v500_acr_q7_lp_auc", f"{c500['ACRAL_113']['qwen2_5_vl_7b_logprob']['auroc']:.4f}"),
        ("v500_acr_q7_lp_spec", f"{100*c500['ACRAL_113']['qwen2_5_vl_7b_logprob']['cvplus_global']['specificity']:.1f}"),
        ("v500_n120_ens_auc", f"{vm['nested_120_4way']['p_mal_ensemble']['auroc']:.4f}"),
        ("v500_n120_dz_auc", f"{vm['nested_120_4way']['p_mal_dermfm_zero']['auroc']:.4f}"),
        ("v500_n120_dz_gem_p", f"{vm['canonical_dermfm_vs_gemini_120_delong_p']:.4f}"),
        ("v500_n120_gem_auc", f"{vm['nested_120_4way']['gemini_3_5_flash_verbal']['auroc']:.4f}"),
        ("v500_n120_q7_auc", f"{vm['nested_120_4way']['qwen2_5_vl_7b_logprob']['auroc']:.4f}"),
        ("v500_n120_mg_lp_auc", f"{vm['nested_120_4way']['medgemma_4b_it_logprob']['auroc']:.4f}"),
        ("v500_acral_min_mal", f"{vm['acral_113_cvplus_tail_diagnostic']['lowest_3_malignant_p_mal'][0]:.4f}"),
        ("v500_fst_dz_auc", f"{c500['FST_IV_VI_218']['p_mal_dermfm_zero']['auroc']:.4f}"),
        ("v500_fst_q7_vb_auc", f"{c500['FST_IV_VI_218']['qwen2_5_vl_7b_verbal']['auroc']:.4f}"),
        ("v500_fst_q3_vb_auc", f"{c500['FST_IV_VI_218']['qwen2_5_vl_3b_instruct_verbal']['auroc']:.4f}"),
        ("v500_acr_q7_vb_auc", f"{c500['ACRAL_113']['qwen2_5_vl_7b_verbal']['auroc']:.4f}"),
        ("v500_acr_q3_vb_auc", f"{c500['ACRAL_113']['qwen2_5_vl_3b_instruct_verbal']['auroc']:.4f}"),
        ("v500_mg_acr_binom_sd", f"{100*vm['medgemma_acral_cvplus_diagnostic']['theoretical_binomial_sd_alpha05']:.2f}%"),
        ("v500_mg_acr_binom_p", f"{vm['medgemma_acral_cvplus_diagnostic']['one_sided_binomial_p_gt_005']:.4f}"),
        # Frontier 27B / 32B native-bfloat16 scaling law checks
        ("v500_ov_mg27_lp_auc", f"{c500['OVERALL_500']['medgemma_27b_it_logprob']['auroc']:.4f}"),
        ("v500_ov_mg27_vb_auc", f"{c500['OVERALL_500']['medgemma_27b_it_verbal']['auroc']:.4f}"),
        ("v500_ov_mg27_lp_spec", f"{100*c500['OVERALL_500']['medgemma_27b_it_logprob']['cvplus_global']['specificity']:.1f}%"),
        ("v500_ov_mg27_vb_spec", f"{100*c500['OVERALL_500']['medgemma_27b_it_verbal']['cvplus_global']['specificity']:.1f}%"),
        ("v500_ov_mg27_lp_abst", f"{100*c500['OVERALL_500']['medgemma_27b_it_logprob']['cvplus_global']['abstention_rate']:.1f}%"),
        ("v500_ov_mg27_vb_abst", f"{100*c500['OVERALL_500']['medgemma_27b_it_verbal']['cvplus_global']['abstention_rate']:.1f}%"),
        ("v500_ov_mg27_vb_tie", str(c500['OVERALL_500']['medgemma_27b_it_verbal']['largest_tie_group'])),
        ("v500_ov_q32_lp_auc", f"{c500['OVERALL_500']['qwen2_5_vl_32b_logprob']['auroc']:.4f}"),
        ("v500_ov_q32_vb_auc", f"{c500['OVERALL_500']['qwen2_5_vl_32b_verbal']['auroc']:.4f}"),
        ("v500_ov_q32_lp_abst", f"{100*c500['OVERALL_500']['qwen2_5_vl_32b_logprob']['cvplus_global']['abstention_rate']:.1f}%"),
        ("v500_ov_q32_vb_abst", f"{100*c500['OVERALL_500']['qwen2_5_vl_32b_verbal']['cvplus_global']['abstention_rate']:.1f}%"),
        ("v500_ov_q32_vb_tie", str(c500['OVERALL_500']['qwen2_5_vl_32b_verbal']['largest_tie_group'])),
        ("v500_fst_mg27_lp_auc", f"{c500['FST_IV_VI_218']['medgemma_27b_it_logprob']['auroc']:.4f}"),
        ("v500_fst_q32_lp_auc", f"{c500['FST_IV_VI_218']['qwen2_5_vl_32b_logprob']['auroc']:.4f}"),
        ("v500_acr_mg27_lp_auc", f"{c500['ACRAL_113']['medgemma_27b_it_logprob']['auroc']:.4f}"),
        ("v500_acr_mg27_lp_spec", f"{100*c500['ACRAL_113']['medgemma_27b_it_logprob']['cvplus_global']['specificity']:.1f}%"),
        ("v500_acr_q32_lp_auc", f"{c500['ACRAL_113']['qwen2_5_vl_32b_logprob']['auroc']:.4f}"),
        ("v500_n120_mg27_lp_auc", f"{vm['nested_120_4way']['medgemma_27b_it_logprob']['auroc']:.4f}"),
        ("v500_n120_q32_lp_auc", f"{vm['nested_120_4way']['qwen2_5_vl_32b_logprob']['auroc']:.4f}"),
    ])

    # EG-DR-ACI checks (Tier-A internal validation + Tier-B routed targets)
    tav = sc["tier_a_internal_controller_validation"]
    eg = sc["ess_gated_dr_aci_by_target"]
    checks.extend([
        ("eg_ta_ipw10_sens", f"{100*tav['ipw_10pct_std']['sensitivity_mean']:.2f}"),
        ("eg_ta_dr10_nobank_sens", f"{100*tav['dr_10pct_no_bank']['sensitivity_mean']:.2f}"),
        ("eg_ta_dr5_bank_sens", f"{100*tav['dr_bank_5pct']['sensitivity_mean']:.2f}"),
        ("eg_ta_dr10_bank_sens", f"{100*tav['dr_bank_10pct']['sensitivity_mean']:.2f}"),
        ("eg_ta_dr20_bank_sens", f"{100*tav['dr_bank_20pct']['sensitivity_mean']:.2f}"),
        ("eg_pooled_5_sens", f"{100*eg['TIER_B_POOLED']['routed']['audit_5pct']['sensitivity_mean']:.2f}"),
        ("eg_pooled_10_sens", f"{100*eg['TIER_B_POOLED']['routed']['audit_10pct']['sensitivity_mean']:.2f}"),
        ("eg_pooled_10_eff_sp", f"{100*eg['TIER_B_POOLED']['routed']['audit_10pct']['effective_specificity_mean']:.2f}"),
        ("eg_pooled_20_sens", f"{100*eg['TIER_B_POOLED']['routed']['audit_20pct']['sensitivity_mean']:.2f}"),
        ("eg_mra_10_sens", f"{100*eg['MRA_MIDAS']['routed']['audit_10pct']['sensitivity_mean']:.2f}"),
        ("eg_mra_10_eff_sp", f"{100*eg['MRA_MIDAS']['routed']['audit_10pct']['effective_specificity_mean']:.2f}"),
        ("eg_ddi_5_sens", f"{100*eg['DDI']['routed']['audit_5pct']['sensitivity_mean']:.2f}"),
        ("eg_ddi_10_sens", f"{100*eg['DDI']['routed']['audit_10pct']['sensitivity_mean']:.2f}"),
        ("eg_ddi_20_sens", f"{100*eg['DDI']['routed']['audit_20pct']['sensitivity_mean']:.2f}"),
        ("eg_ddi2_5_sens", f"{100*eg['DDI2']['routed']['audit_5pct']['sensitivity_mean']:.2f}"),
        ("eg_ddi2_10_sens", f"{100*eg['DDI2']['routed']['audit_10pct']['sensitivity_mean']:.2f}"),
        ("eg_ddi2_10_sd", f"{100*eg['DDI2']['routed']['audit_10pct']['sensitivity_sd']:.2f}%"),
        ("eg_ddi2_10_frz", f"{eg['DDI2']['routed']['audit_10pct']['max_consecutive_freeze_mean']:.1f}"),
        ("eg_ddi2_20_sens", f"{100*eg['DDI2']['routed']['audit_20pct']['sensitivity_mean']:.2f}"),
        ("eg_fst_5_sens", f"{100*eg['FST_IV_VI']['routed']['audit_5pct']['sensitivity_mean']:.2f}"),
        ("eg_fst_10_sens", f"{100*eg['FST_IV_VI']['routed']['audit_10pct']['sensitivity_mean']:.2f}"),
        ("eg_fst_20_sens", f"{100*eg['FST_IV_VI']['routed']['audit_20pct']['sensitivity_mean']:.2f}"),
        # Internal Tier-A high-ESS positive control + shifted gate diagnostics
        ("eg_ta_pos_ess_pct", f"{100*tav['high_ess_positive_control_milk10k_test']['ess_ratio_all']:.1f}%"),
        ("eg_ta_pos_abst", f"{100*tav['high_ess_positive_control_milk10k_test']['wcp_label_free']['abstention_rate']:.2f}%"),
        ("eg_ta_pos_pinf", f"{tav['high_ess_positive_control_milk10k_test']['median_p_inf']:.4f}"),
        ("eg_ta_d7_ess_pct", f"{100*tav['wcp']['ess_ratio_all']:.1f}%"),
        ("eg_ta_d7_abst", f"{100*tav['wcp']['wcp_label_free']['abstention_rate']:.2f}%"),
        ("eg_ta_d7_pinf", f"{tav['wcp']['median_p_inf']:.4f}"),
        ("wcp_mra_pinf", f"{wm['median_p_inf']:.4f}"),
        ("wcp_pooled_pinf", f"{wp['median_p_inf']:.4f}"),
        ("wcp_ddi_pinf", f"{wd['median_p_inf']:.4f}"),
        ("wcp_ddi2_pinf", f"{wd2['median_p_inf']:.4f}"),
        ("eg_ddi2_10_q1_frz", f"{eg['DDI2']['routed']['audit_10pct']['q1_max_consecutive_freeze_mean']:.1f}"),
        ("eg_pooled_10_q1_frz", f"{eg['TIER_B_POOLED']['routed']['audit_10pct']['q1_max_consecutive_freeze_mean']:.1f}"),
        ("v500_tierb_ens_auc", f"{vm['tier_split_500']['TIER_B_EXTERNAL_303']['p_mal_ensemble']['auroc']:.4f}"),
        ("v500_tierb_q7_auc", f"{vm['tier_split_500']['TIER_B_EXTERNAL_303']['qwen2_5_vl_7b_logprob']['auroc']:.4f}"),
        ("t1_tierb_dz_auc", f"{em['standalone_dermfm_zero']['TIER_B_EXTERNAL']['auroc']:.4f}"),
        ("t1_tierb_stk_auc", f"{em['val_logistic_stack']['TIER_B_EXTERNAL']['auroc']:.4f}"),
        ("t1_fst13_dz_auc", f"{em['standalone_dermfm_zero']['FST_I_III']['auroc']:.4f}"),
        ("t1_fst13_stk_auc", f"{em['val_logistic_stack']['FST_I_III']['auroc']:.4f}"),
        # Strict full-cell Table 1 AUPRC & Brier checks across Tier-A, Tier-B, FST I-III (prevents drift)
        ("t1_tiera_dz_auprc", f"{em['standalone_dermfm_zero']['TIER_A_INTERNAL']['auprc']:.4f}"),
        ("t1_tiera_dz_brier", f"{em['standalone_dermfm_zero']['TIER_A_INTERNAL']['calibration']['brier']:.4f}"),
        ("t1_tierb_dz_auprc", f"{em['standalone_dermfm_zero']['TIER_B_EXTERNAL']['auprc']:.4f}"),
        ("t1_tierb_dz_brier", f"{em['standalone_dermfm_zero']['TIER_B_EXTERNAL']['calibration']['brier']:.4f}"),
        ("t1_fst13_dz_auprc", f"{em['standalone_dermfm_zero']['FST_I_III']['auprc']:.4f}"),
        ("t1_fst13_dz_brier", f"{em['standalone_dermfm_zero']['FST_I_III']['calibration']['brier']:.4f}"),
        ("t1_tierb_eq_auprc", f"{em['equal_logit_avg']['TIER_B_EXTERNAL']['auprc']:.4f}"),
        ("t1_tierb_eq_brier", f"{em['equal_logit_avg']['TIER_B_EXTERNAL']['calibration']['brier']:.4f}"),
        ("t1_tiera_stk_auprc", f"{em['val_logistic_stack']['TIER_A_INTERNAL']['auprc']:.4f}"),
        ("t1_tiera_stk_brier", f"{em['val_logistic_stack']['TIER_A_INTERNAL']['calibration']['brier']:.4f}"),
        ("t1_tierb_stk_auprc", f"{em['val_logistic_stack']['TIER_B_EXTERNAL']['auprc']:.4f}"),
        ("t1_tierb_stk_brier", f"{em['val_logistic_stack']['TIER_B_EXTERNAL']['calibration']['brier']:.4f}"),
        ("t1_fst13_stk_auprc", f"{em['val_logistic_stack']['FST_I_III']['auprc']:.4f}"),
        ("t1_fst13_stk_brier", f"{em['val_logistic_stack']['FST_I_III']['calibration']['brier']:.4f}"),
        # Strict Table 2a IPW-10% q1 freeze checks
        ("t2a_ipw10_mra_q1frz", f"{fb_m['ipw_audit_10pct']['q1_max_consecutive_freeze_mean']:.1f}"),
        ("t2a_ipw10_fst_q1frz", f"{sc['online_aci_feedback_regimes']['FST_IV_VI']['ipw_audit_10pct']['q1_max_consecutive_freeze_mean']:.1f}"),
        # Strict Draft 15 forensic checks (stratum-malignant p_inf, melanoma FNs, Tier-B MG4B, RAG unfiltered SCC/AKIEC bleed)
        ("d15_mra_pinf_mal", f"{stats['draft15_forensic_audits']['wcp_stratum_malignant_p_inf_audit']['MRA_MIDAS']['median_p_inf_stratum_mal']:.4f}"),
        ("d15_mra_q1_clamped", f"{100*stats['draft15_forensic_audits']['wcp_stratum_malignant_p_inf_audit']['MRA_MIDAS']['wcp_q1_clamped_frac']:.1f}%"),
        ("d15_v500_tb_mg4_auc", f"{vm['tier_split_500']['TIER_B_EXTERNAL_303']['medgemma_4b_it_logprob']['auroc']:.4f}"),
        ("d15_rag_scc_unf_bleed", f"{100*stats['rag_retrieval_relevance_audit_v2']['unfiltered']['ground_truth_biopsy_to_guideline']['sccka_akiec']['wrong_cancer_bleed_rate']:.1f}%"),
        ("d15_mel_fn_fm", f"{stats['draft15_forensic_audits']['missed_cancer_histology']['dermfm_zero']['melanoma_missed']}/41"),
        ("d15_mel_fn_stk", f"{stats['draft15_forensic_audits']['missed_cancer_histology']['val_logistic_stack']['melanoma_missed']}/45"),
        # Draft 16 melanoma-conditional conformal floor, asymmetric MedSAM post-gate, and 5-vs-6 token audit
        ("d16_mel_guard_stk_sens", f"{100*stats['draft15_forensic_audits']['melanoma_conditional_conformal_guard']['models']['val_logistic_stack']['melanoma_sensitivity']:.2f}%"),
        ("d16_mel_guard_stk_spec", f"{100*stats['draft15_forensic_audits']['melanoma_conditional_conformal_guard']['models']['val_logistic_stack']['overall_specificity']:.2f}%"),
        ("d16_mel_guard_fm_sens", f"{100*stats['draft15_forensic_audits']['melanoma_conditional_conformal_guard']['models']['dermfm_zero']['melanoma_sensitivity']:.2f}%"),
        ("d16_mel_guard_fm_spec", f"{100*stats['draft15_forensic_audits']['melanoma_conditional_conformal_guard']['models']['dermfm_zero']['overall_specificity']:.2f}%"),
        ("d16_asym_medsam_sens", f"{100*stats['draft15_forensic_audits']['asymmetric_medsam_post_gate_dermfm_zero']['post_gate_sensitivity']:.2f}%"),
        ("d16_asym_medsam_spec", f"{100*stats['draft15_forensic_audits']['asymmetric_medsam_post_gate_dermfm_zero']['post_gate_specificity']:.2f}%"),
        ("d16_asym_medsam_ref", f"{100*stats['draft15_forensic_audits']['asymmetric_medsam_post_gate_dermfm_zero']['post_gate_referral']:.2f}%"),
        ("d16_tok5v6_rho", f"{stats['draft15_forensic_audits']['vlm_token_variant_5vs6_audit_60']['spearman_rho']:.4f}"),
        # Draft 17 Val. Logistic Stack MedSAM post-gate, stratified melanoma floor + DCA, and all-500 Qwen-32B mass proof
        ("d17_asym_medsam_stk_sens", f"{100*stats['draft15_forensic_audits']['asymmetric_medsam_post_gate_all_models']['val_logistic_stack']['post_gate_sensitivity']:.2f}%"),
        ("d17_asym_medsam_stk_spec", f"{100*stats['draft15_forensic_audits']['asymmetric_medsam_post_gate_all_models']['val_logistic_stack']['post_gate_specificity']:.2f}%"),
        ("d17_asym_medsam_stk_ref", f"{100*stats['draft15_forensic_audits']['asymmetric_medsam_post_gate_all_models']['val_logistic_stack']['post_gate_referral']:.2f}%"),
        ("d17_mel_floor_clin_sens", f"{100*stats['draft15_forensic_audits']['melanoma_conditional_conformal_guard']['models']['val_logistic_stack']['stratified_melanoma_sensitivity']['clinical_only']['floor_sensitivity']:.2f}%"),
        ("d17_mel_floor_tb_sens", f"{100*stats['draft15_forensic_audits']['melanoma_conditional_conformal_guard']['models']['val_logistic_stack']['stratified_melanoma_sensitivity']['tier_b']['floor_sensitivity']:.2f}%"),
        ("d17_mel_floor_dca_10pct", f"+{stats['draft15_forensic_audits']['melanoma_conditional_conformal_guard']['models']['val_logistic_stack']['dca_under_floor']['10pct']['pt_10']['conformal_floor_nb']:.4f}"),
        ("d17_q32_mass_med", f"{100*stats['draft15_forensic_audits']['vlm_qwen32b_residual_mass_proof']['median_5var_softmax_mass']:.4f}%"),
        ("d17_q32_adv_auc_max", f"{stats['draft15_forensic_audits']['vlm_qwen32b_residual_mass_proof']['adversarial_6var_auroc_max']:.4f}"),
        # Draft 18 joint MedSAM + melanoma-floor & corrected Stack subgroup DCA
        ("d18_joint_medsam_mel_sens", f"{100*stats['draft15_forensic_audits']['asymmetric_medsam_post_gate_all_models']['val_logistic_stack']['joint_with_mel_floor_sensitivity']:.2f}%"),
        ("d18_joint_medsam_mel_spec", f"{100*stats['draft15_forensic_audits']['asymmetric_medsam_post_gate_all_models']['val_logistic_stack']['joint_with_mel_floor_specificity']:.2f}%"),
        ("d18_joint_medsam_mel_ref", f"{100*stats['draft15_forensic_audits']['asymmetric_medsam_post_gate_all_models']['val_logistic_stack']['joint_with_mel_floor_referral']:.2f}%"),
        ("d18_sub_dca_tb_base", f"+{stats['draft15_forensic_audits']['dca_subgroup_conformal']['val_stack_tier_b_external']['10pct']['pt_10']['conformal_nb']:.4f}"),
        ("d18_sub_dca_fst_base", f"+{stats['draft15_forensic_audits']['dca_subgroup_conformal']['val_stack_fst_iv_vi']['10pct']['pt_10']['conformal_nb']:.4f}"),
    ])

    # Component ablation at 10% audit (isolating alpha0=0.01 vs AIPW+sqrt+Bank)
    ca = sc["eg_dr_aci_component_ablation_10pct"]
    checks.extend([
        ("ca_pooled_a05_bank_spec", f"{100*ca['TIER_B_POOLED']['aipw_sqrt_bank_a005']['effective_specificity_mean']:.2f}"),
        ("ca_pooled_a05_bank_frz", f"{ca['TIER_B_POOLED']['aipw_sqrt_bank_a005']['max_consecutive_freeze_mean']:.1f}"),
        ("ca_ddi2_a05_bank_sd", f"{100*ca['DDI2']['aipw_sqrt_bank_a005']['sensitivity_sd']:.2f}%"),
        ("ca_ddi2_a05_bank_spec", f"{100*ca['DDI2']['aipw_sqrt_bank_a005']['effective_specificity_mean']:.2f}"),
        ("ca_ddi2_a05_bank_frz", f"{ca['DDI2']['aipw_sqrt_bank_a005']['max_consecutive_freeze_mean']:.1f}"),
        ("ca_ddi2_a01_nb_sens", f"{100*ca['DDI2']['aipw_sqrt_a001_nobank']['sensitivity_mean']:.2f}"),
        ("ca_pooled_ipw05_frz", f"{ca['TIER_B_POOLED']['ipw_baseline_a005']['max_consecutive_freeze_mean']:.1f}"),
        ("ca_ddi_ipw05_frz", f"{ca['DDI']['ipw_baseline_a005']['max_consecutive_freeze_mean']:.1f}"),
        ("ca_ddi2_ipw05_frz", f"{ca['DDI2']['ipw_baseline_a005']['max_consecutive_freeze_mean']:.1f}"),
        ("ca_pooled_ipw01_sens", f"{100*ca['TIER_B_POOLED']['ipw_baseline_a001']['sensitivity_mean']:.2f}%"),
        ("ca_ddi_ipw01_sens", f"{100*ca['DDI']['ipw_baseline_a001']['sensitivity_mean']:.2f}%"),
        ("ca_ddi2_ipw01_sens", f"{100*ca['DDI2']['ipw_baseline_a001']['sensitivity_mean']:.2f}%"),
        ("ca_pooled_ipw01_frz", f"{ca['TIER_B_POOLED']['ipw_baseline_a001']['max_consecutive_freeze_mean']:.1f}"),
        ("ca_ddi_ipw01_frz", f"{ca['DDI']['ipw_baseline_a001']['max_consecutive_freeze_mean']:.1f}"),
        ("ca_ddi2_ipw01_frz", f"{ca['DDI2']['ipw_baseline_a001']['max_consecutive_freeze_mean']:.1f}"),
    ])

    # Paired modality audit + controlled dual-view paired-139 ablation (native bfloat16)
    pa = vm["paired_modality_audit"]["by_dataset"]
    dv = vm["paired_139_dualview_ablation"]["models"]
    checks.extend([
        ("pa_milk_ens", f"{pa['milk10k']['ensemble_auroc']:.3f}"),
        ("dv_q7_sv", f"{dv['qwen2_5_vl_7b']['single_view_auroc']:.4f}"),
        ("dv_q7_dv", f"{dv['qwen2_5_vl_7b']['dual_view_auroc']:.4f}"),
        ("dv_q7_p", f"{dv['qwen2_5_vl_7b']['delong_p']:.4f}"),
        ("dv_mg4_sv", f"{dv['medgemma_4b_it']['single_view_auroc']:.4f}"),
        ("dv_mg4_dv", f"{dv['medgemma_4b_it']['dual_view_auroc']:.4f}"),
        ("dv_mg4_p", f"{dv['medgemma_4b_it']['delong_p']:.4f}"),
        # Multi-modality Tier-A (n=1,099) p_inf gate controls
        ("ta_mm_iid_pinf", f"{tav['tier_a_shifted_gate_checks']['multimod_tier_a_cal_to_test']['median_p_inf']:.4f}"),
        ("ta_mm_d7_pinf", f"{tav['tier_a_shifted_gate_checks']['multimod_tier_a_minus_derm7pt_to_derm7pt']['median_p_inf']:.4f}"),
        ("ta_mm_milk_pinf", f"{tav['tier_a_shifted_gate_checks']['multimod_tier_a_minus_milk10k_to_milk10k']['median_p_inf']:.4f}"),
        # FAISS n_mal>=20 production quarantine
        ("faiss_q20_sup", f"{fr['min_stratum_malignant_20_quarantine']['OVERALL']['n_supported']:,}"),
        ("faiss_q20_acr_sens", f"{100*fr['min_stratum_malignant_20_quarantine']['ACRAL_GLABROUS']['supported_majority_vote_sensitivity']:.1f}%"),
    ])

    # 27B / 32B modality Simpson's paradox vs biopsy conservatism diagnostics
    sdg = vm["scaling_diagnostics"]
    checks.extend([
        ("sd_mg4_sat", f"{100*sdg['medgemma_4b_it']['sat_extreme_ge099_or_le001']:.1f}%"),
        ("sd_mg27_sat", f"{100*sdg['medgemma_27b_it']['sat_extreme_ge099_or_le001']:.1f}%"),
        ("sd_mg27_clin", f"{sdg['medgemma_27b_it']['modality_logprob_auroc']['clinical']:.3f}"),
        ("sd_mg27_pair", f"{sdg['medgemma_27b_it']['modality_logprob_auroc']['paired']:.3f}"),
        ("sd_mg27_derm", f"{sdg['medgemma_27b_it']['modality_logprob_auroc']['dermoscopic']:.3f}"),
        ("sd_q7_vb_pos", f"{100*sdg['qwen2_5_vl_7b']['verbal_biopsy_call_rate']:.1f}%"),
        ("sd_q32_vb_pos", f"{100*sdg['qwen2_5_vl_32b']['verbal_biopsy_call_rate']:.1f}%"),
        ("sd_q32_sat", f"{100*sdg['qwen2_5_vl_32b']['sat_extreme_ge099_or_le001']:.1f}%"),
    ])

    # Phase 4: Category-routed RAG v2 & MedSAM 869/877
    rv2 = stats["rag_retrieval_relevance_audit_v2"]["category_routed"]
    checks.extend([
        ("rag_v2_q_prec4", f"{100*rv2['query_to_guideline']['OVERALL']['precision_at_4']:.1f}%"),
        ("rag_v2_q_bleed", f"{100*rv2['query_to_guideline']['OVERALL']['wrong_cancer_bleed_rate']:.1f}%"),
        ("rag_v2_gt_prec4", f"{100*rv2['ground_truth_biopsy_to_guideline']['OVERALL']['precision_at_4']:.1f}%"),
        ("rag_v2_gt_bleed", f"{100*rv2['ground_truth_biopsy_to_guideline']['OVERALL']['wrong_cancer_bleed_rate']:.1f}%"),
        ("rag_v2_ben_inv", f"{100*rv2['non_3class_72_cases']['low_risk_monitor_benign']['invasive_term_rate']:.1f}%"),
        ("medsam_val_valid", str(vc["n_val_valid_roi_masks"])),
        ("medsam_val_empty", str(vc["n_val_empty_or_tiny_masks"])),
        ("medsam_val_total", str(vc["n_val_in_scope"])),
    ])

    # Sensitivity analyses
    ab_m = stats["ablations"]["missing_metadata_masking"]["cohorts"]
    ab_v = stats["ablations"]["vovk_exact_order_statistic"]
    checks.extend([
        ("abl_ddi_unmasked_mal_med", f"{ab_m['ddi']['unmasked_p_mal_malignant']['median']:.4f}"),
        ("abl_ddi_masked_mal_med", f"{ab_m['ddi']['masked_p_mal_malignant']['median']:.4f}"),
        ("abl_fst_delta_auroc", f"+{ab_m['FST_IV_VI']['delta_auroc']:.4f}"),
        ("vovk_delta_spec_pp", f"{ab_v['alpha_fn_05_overall']['delta_specificity_pp']:.2f}"),
        ("vovk_bald10_exact_spec", f"{100*ab_v['bald_acral_sweep']['0.10']['exact_Sk']['specificity']:.2f}"),
    ])
    return checks


def main() -> int:
    stats = json.loads((PROCESSED_DIR / "paper_stats_verified.json").read_text(encoding="utf-8"))
    md_text = (PAPER_DIR / "manuscript.md").read_text(encoding="utf-8")
    tex_text = (PAPER_DIR / "manuscript.tex").read_text(encoding="utf-8")
    bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    chk_text = (PAPER_DIR / "REPORTING_CHECKLISTS.md").read_text(encoding="utf-8")

    # 1. Word counts
    title_line = md_text.splitlines()[0].lstrip("#").strip()
    title_wc = _word_count(title_line)
    abstract_txt = _extract_md_section(md_text, "Abstract", ["Introduction"])
    abstract_wc = _word_count(abstract_txt)
    intro_txt = _extract_md_section(md_text, "Introduction", ["Results"])
    results_txt = _extract_md_section(md_text, "Results", ["Discussion"])
    disc_txt = _extract_md_section(md_text, "Discussion", ["Methods"])
    methods_md = _extract_md_section(md_text, "Methods", ["Tables"])
    main_wc = _word_count(intro_txt) + _word_count(results_txt) + _word_count(disc_txt)

    # 2. Numeric consistency check
    checks = _build_expected_checks(stats)
    missing_md = [(lbl, val) for lbl, val in checks if val not in md_text]
    tex_norm = tex_text.replace(r"\%", "%").replace("$-", "−").replace("$+", "+")
    missing_tex = [
        (lbl, val)
        for lbl, val in checks
        if val not in tex_norm and val.replace("−", "-") not in tex_norm
    ]

    # 3. Strict unescaped % check in manuscript.tex
    unescaped_pct_lines = []
    for idx, line in enumerate(tex_text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("%"):
            continue
        # Allow intentional trailing macro-end % (e.g., "{%" or "\end{tabular}%")
        if re.search(r"(?<!\\)%", line):
            if stripped.endswith("{%") or stripped.endswith(r"\end{tabular}%"):
                # ensure no OTHER unescaped % earlier on the same line
                if not re.search(r"(?<!\\)%", line[:-1]):
                    continue
            unescaped_pct_lines.append((idx, stripped[:120]))

    # 4. Zero PENDING & zero prose/Methods code-path leaks
    pending_hits = {
        "manuscript.md": len(re.findall(r"\bpending\b", md_text, re.IGNORECASE)),
        "manuscript.tex": len(re.findall(r"\bpending\b", tex_text, re.IGNORECASE)),
        "REPORTING_CHECKLISTS.md": len(re.findall(r"\[?\bPENDING\b\]?", chk_text)),
    }
    zero_pending_ok = all(v == 0 for v in pending_hits.values())

    forbidden_main = [
        "parquet", "v2_dermfm_zero", "rag_scribe", "src_key_padding_mask",
        "_prep_image_fast", "np.quantile", "localhost:11434", "ARM1_", "ARM2_", "ARM3_", "ARM4_",
        "IEC_OSF_PROTOCOL", "DECIDE-AI", "analyze_mrmc_study",
        "GPU nodes were unavailable", "Turing compute",
    ]
    md_main = "\n".join([abstract_txt, intro_txt, results_txt, disc_txt])
    tex_main = _extract_tex_between(tex_text, r"\\begin\{abstract\}", r"\\end\{abstract\}") + "\n" + _extract_tex_between(tex_text, r"\\section\{Introduction\}", r"\\section\{Methods\}")
    leaks_main = [t for t in forbidden_main if (t in md_main or t in tex_main)]

    methods_tex = _extract_tex_between(tex_text, r"\\section\{Methods\}", r"\\section\*\{Declarations\}")
    forbidden_methods = [".py", "faiss.omp", "scripts/", "backend/", "data/processed/"]
    leaks_methods_md = [t for t in forbidden_methods if t in methods_md]
    leaks_methods_tex = [t for t in forbidden_methods if t in methods_tex]

    typo_hits = [
        m.group(0)
        for m in re.finditer(r"strong\s+ong|guarantee\s+ntee|\btratified\b|¹1", md_text + "\n" + tex_text, re.I)
    ]

    # 5. BibTeX citation verification (also assert ZERO unused bib entries!)
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))
    cite_blocks = re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex_text)
    cited_keys = {k.strip() for blk in cite_blocks for k in blk.split(",") if k.strip()}
    missing_bib = sorted(cited_keys - bib_keys)
    unused_bib = sorted(bib_keys - cited_keys)

    # 6. Figures, PDF, weights & caches
    fig_stems = [
        "fig1_architecture",
        "fig2_external_conformal_and_adaptation",
        "fig3_vlm_fair_benchmark",
        "fig4_pipeline_audits",
    ]
    fig_status = {
        f"{stem}{ext}": ((FIG_DIR / f"{stem}{ext}").exists(), (FIG_DIR / f"{stem}{ext}").stat().st_size if (FIG_DIR / f"{stem}{ext}").exists() else 0)
        for stem in fig_stems
        for ext in (".pdf", ".png")
    }
    pdf_path = PAPER_DIR / "manuscript.pdf"
    pdf_ok = pdf_path.exists() and pdf_path.stat().st_size > 100000
    pdf_missing_tokens: list[str] = []
    if pdf_ok:
        try:
            import pypdf

            reader = pypdf.PdfReader(str(pdf_path))
            pdf_txt = "\n".join((p.extract_text() or "") for p in reader.pages)
            pdf_txt_norm = pdf_txt.replace("\u2212", "-").replace("–", "-")
            for tok in [
                "-1.106", "-1.205", "96.22", "97.28", "96.27", "46.0",
                "0.7021", "0.6639", "0.6140", "0.6495", "30.7%", "0.0379",
                "0.5089", "0.5268", "83.3%", "18.33%", "Extended Data Table 1",
            ]:
                if tok not in pdf_txt_norm:
                    pdf_missing_tokens.append(tok)
            if "Table 4: Extended Data Table 1" in pdf_txt_norm or "safety-guaranteed" in pdf_txt_norm.lower():
                pdf_missing_tokens.append("REGRESSION_FOUND_IN_PDF")
        except Exception as exc:
            pdf_missing_tokens.append(f"pypdf_error:{exc}")
    pdf_extract_ok = pdf_ok and len(pdf_missing_tokens) == 0

    weights_ok = all((WEIGHTS_DIR / w).exists() for w in ["medsam_vit_b.pth", "v2_dermfm_zero.pt", "v2_dermlip_panderm.pt", "v2_dinov2_vitb14.pt", "qc_artifact_mlp_dermfm_zero_retrained.pt"])
    n_flash = sum(1 for i in range(120) if json.loads((STUDY_CACHE_DIR / f"CASE_{i:03d}" / "ARM2_FRONTIER_VLM.json").read_text())["model_name"] == "gemini-3.5-flash")
    n_lite = sum(1 for i in range(120) if json.loads((STUDY_CACHE_DIR / f"CASE_{i:03d}" / "ARM2_FLASH_LITE_SUPPLEMENTARY.json").read_text())["model_name"] == "gemini-3.5-flash-lite")
    cache_ok = (n_flash == 120 and n_lite == 120)

    # Check title <= 18 words
    wc_ok = (title_wc <= 18) and (abstract_wc <= 200) and (main_wc <= 4000)
    num_ok = len(missing_md) == 0 and len(missing_tex) == 0
    tex_pct_ok = len(unescaped_pct_lines) == 0
    hygiene_ok = zero_pending_ok and not leaks_main and not leaks_methods_md and not leaks_methods_tex and not typo_hits
    figs_ok = all(ex and sz > 10000 for ex, sz in fig_status.values())
    all_ok = wc_ok and num_ok and tex_pct_ok and hygiene_ok and (len(missing_bib) == 0) and (len(unused_bib) == 0) and figs_ok and pdf_ok and pdf_extract_ok and weights_ok and cache_ok

    lines = [
        "# Manuscript Consistency Audit Report",
        "",
        f"**Overall Status:** {'PASS' if all_ok else 'FAIL'}",
        "",
        "## 1. Word-Count Limits",
        "| Section | Words | Limit | Status |",
        "| :--- | :---: | :---: | :---: |",
        f"| Title | {title_wc} | ≤ 18 | {'PASS' if title_wc <= 18 else 'FAIL'} |",
        f"| Abstract | {abstract_wc} | ≤ 200 | {'PASS' if abstract_wc <= 200 else 'FAIL'} |",
        f"| Main Text (Intro + Results + Discussion) | {main_wc} | ≤ 4,000 | {'PASS' if main_wc <= 4000 else 'FAIL'} |",
        f"| — Introduction | {_word_count(intro_txt)} | — | — |",
        f"| — Results | {_word_count(results_txt)} | — | — |",
        f"| — Discussion | {_word_count(disc_txt)} | — | — |",
        "",
        "## 2. Automated Numeric Verification (`paper_stats_verified.json`)",
        f"- **Checks evaluated:** {len(checks)}",
        f"- **Numeric mismatches (`manuscript.md`):** {len(missing_md)}",
        f"- **Numeric mismatches (`manuscript.tex`):** {len(missing_tex)}",
    ]
    for lbl, val in missing_md[:20]:
        lines.append(f"  - MISSING MD: `{lbl}` = `{val}`")
    for lbl, val in missing_tex[:20]:
        lines.append(f"  - MISSING TEX: `{lbl}` = `{val}`")

    lines.extend([
        "",
        "## 3. LaTeX Safety & Prose Hygiene",
        f"- Unescaped `%` lines in `manuscript.tex`: {len(unescaped_pct_lines)} {'PASS' if tex_pct_ok else 'FAIL'}",
        f"- Pending markers (`md/tex/checklists`): {pending_hits['manuscript.md']}/{pending_hits['manuscript.tex']}/{pending_hits['REPORTING_CHECKLISTS.md']} {'PASS' if zero_pending_ok else 'FAIL'}",
        f"- Code/enum leaks in main prose: {len(leaks_main)} {leaks_main if leaks_main else ''}",
        f"- Path/thread leaks in Methods (`md/tex`): {len(leaks_methods_md)}/{len(leaks_methods_tex)} {leaks_methods_md + leaks_methods_tex if (leaks_methods_md or leaks_methods_tex) else ''}",
        f"- Garbled copy-edit typos: {len(typo_hits)} {typo_hits if typo_hits else ''}",
        "",
        "## 4. BibTeX Citation Integrity",
        f"- Unique `\\cite{{}}` keys: {len(cited_keys)} | `references.bib` entries: {len(bib_keys)} | Missing: {len(missing_bib)} | Unused: {len(unused_bib)} {unused_bib if unused_bib else ''}",
        "",
        "## 5. Publication Figures, PDF & Frozen Artifacts",
        f"- All 4 PDF+PNG figure pairs present: {'PASS' if figs_ok else 'FAIL'}",
        f"- `manuscript.pdf`: {'PASS' if pdf_ok else 'FAIL'} ({pdf_path.stat().st_size if pdf_path.exists() else 0:,} bytes)",
        f"- PDF text extraction (CITL signs & headline ACI): {'PASS' if pdf_extract_ok else f'FAIL missing={pdf_missing_tokens}'}",
        f"- Frozen weights + retrained MONET MLP present: {'PASS' if weights_ok else 'FAIL'}",
        f"- Study caches (`flash` / `lite`): {n_flash}/120, {n_lite}/120 ({'PASS' if cache_ok else 'FAIL'})",
        "",
    ])
    for ln, txt in unescaped_pct_lines[:10]:
        lines.append(f"  - UNESCAPED % line {ln}: `{txt}`")

    (PAPER_DIR / "CONSISTENCY_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
