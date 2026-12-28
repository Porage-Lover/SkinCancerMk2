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


def _build_expected_checks(stats: dict[str, Any]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (main_checks, suppl_checks) derived strictly from paper_stats_verified.json."""
    main: list[tuple[str, str]] = []
    suppl: list[tuple[str, str]] = []

    da = stats["dataset_accounting"]
    tr = da["total_raw"]
    main.extend([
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

    oa = stats["option_a_v2_stats"]
    t1 = oa["table1_matched_749"]
    eq = t1["equal_logit_primary"]
    main.extend([
        ("eq_ov_auroc", f"{eq['cohorts']['OVERALL']['auroc']:.4f}"),
        ("eq_ov_slope", f"{eq['cohorts']['OVERALL']['calibration']['slope']:.3f}"),
        ("eq_ov_brier", f"{eq['cohorts']['OVERALL']['calibration']['brier']:.4f}"),
        ("eq_ov_ece", f"{eq['cohorts']['OVERALL']['calibration']['ece']:.4f}"),
        ("eq_ta_auroc", f"{eq['cohorts']['TIER_A_INTERNAL']['auroc']:.4f}"),
        ("eq_tb_auroc", f"{eq['cohorts']['TIER_B_EXTERNAL']['auroc']:.4f}"),
        ("eq_f4_auroc", f"{eq['cohorts']['FST_IV_VI']['auroc']:.4f}"),
        ("eq_f4_spec", f"{100*eq['cohorts']['FST_IV_VI']['conformal_site_cal']['specificity']:.2f}"),
        ("eq_acr_auroc", f"{eq['cohorts']['ACRAL_GLABROUS']['auroc']:.4f}"),
        ("eq_acr_spec", f"{100*eq['cohorts']['ACRAL_GLABROUS']['conformal_site_cal']['specificity']:.2f}"),
        ("dfm_ov_auroc", f"{t1['dermfm_zero_m749']['cohorts']['OVERALL']['auroc']:.4f}"),
        ("dlp_ov_auroc", f"{t1['dermlip_panderm_m749']['cohorts']['OVERALL']['auroc']:.4f}"),
        ("dn2_ov_auroc", f"{t1['dinov2_vitb14_m749']['cohorts']['OVERALL']['auroc']:.4f}"),
    ])
    # Full 5-model x 6-cohort Suppl Table 1a checks
    for mk in ("dermfm_zero_m749", "dermlip_panderm_m749", "dinov2_vitb14_m749", "equal_logit_primary", "val_logistic_stack"):
        for ck in ("OVERALL", "TIER_A_INTERNAL", "TIER_B_EXTERNAL", "FST_I_III", "FST_IV_VI", "ACRAL_GLABROUS"):
            suppl.append((f"st1a_{mk}_{ck}_auc", f"{t1[mk]['cohorts'][ck]['auroc']:.4f}"))

    # Phase 1 checks
    p1 = stats["natcomm_phase1"]
    mvb = p1["subspace_collapse"]["melanoma_vs_benign"]
    for ck in ("OVERALL", "TIER_A_INTERNAL", "TIER_B_EXTERNAL", "CLINICAL_ONLY", "FST_I_III", "FST_IV_VI"):
        main.extend([
            (f"p1_mvb_{ck}_bin", f"{mvb[ck]['binary_p_mal_auroc']:.4f}"),
            (f"p1_mvb_{ck}_h11", f"{mvb[ck]['head11_l_mel_auroc']:.4f}"),
        ])
    # Exact 2,000-resample 95% CI endpoint verification across ALL 7 Table 1b strata (in tex!)
    ci_checks_tex: list[tuple[str, str]] = []
    for ck in ("OVERALL", "TIER_A_INTERNAL", "TIER_B_EXTERNAL", "CLINICAL_ONLY", "FST_I_III", "FST_IV_VI", "ACRAL_GLABROUS"):
        ci_b = mvb[ck]["binary_p_mal_ci"]
        ci_h = mvb[ck]["head11_l_mel_ci"]
        ci_checks_tex.append((f"t1b_ci_{ck}_bin", f"{ci_b[0]:.4f}--{ci_b[1]:.4f}"))
        ci_checks_tex.append((f"t1b_ci_{ck}_h11", f"{ci_h[0]:.4f}--{ci_h[1]:.4f}"))
    main.extend([
        ("p1_mvb_clin_nben", f"{mvb['CLINICAL_ONLY']['n_ben']}"),
        ("p1_mvb_ovr_holm", f"{mvb['OVERALL']['cluster_boot_holm_p']:.4f}"),
        ("p1_mvb_tb_holm", f"{mvb['TIER_B_EXTERNAL']['cluster_boot_holm_p']:.4f}"),
        ("p1_mvb_clin_holm", f"{mvb['CLINICAL_ONLY']['cluster_boot_holm_p']:.4f}"),
        ("p1_nval_11_746", f"{p1['head11_meta']['n_val_11class_746']}"),
    ])
    ep = p1["subspace_collapse"]["endpoints"]
    main.extend([
        ("p1_ep_nat_h11", f"{ep['native']['cohorts']['OVERALL']['head11_sum']:.4f}"),
        ("p1_ep_nat_f4", f"{ep['native']['cohorts']['FST_IV_VI']['head11_sum']:.4f}"),
        ("p1_ep_nat_acr", f"{ep['native']['cohorts']['ACRAL_GLABROUS']['head11_sum']:.4f}"),
        ("p1_ep_ak1_h11", f"{ep['harmonized_ak1']['cohorts']['OVERALL']['head11_sum']:.4f}"),
        ("p1_ep_ak0_bin", f"{ep['harmonized_ak0_invasive']['cohorts']['OVERALL']['binary_p_mal']:.4f}"),
        ("p1_ep_ak0_h11", f"{ep['harmonized_ak0_invasive']['cohorts']['OVERALL']['head11_sum']:.4f}"),
        ("p1_ep_ak0_m7_h11", f"{ep['harmonized_ak0_invasive']['macro_7archive']['head11_sum']:.4f}"),
    ])
    for ds_k in ("milk10k", "bald", "derm7pt", "pad_ufes_20", "mra_midas", "ddi", "ddi2"):
        suppl.append((f"st2a_{ds_k}_h11", f"{ep['native']['by_archive'][ds_k]['head11_sum']:.4f}"))

    mfi = oa["melanoma_floor_isolation_sensitivity"]
    suppl.extend([
        ("st2b_ta_floor_sens", f"{100*mfi['tier_a_only_n127']['overall_sensitivity']:.2f}"),
        ("st2b_perarch_floor_sens", f"{100*mfi['strict_per_archive']['overall_sensitivity']:.2f}"),
    ])

    crc = p1["severity_crc_and_patient_cluster"]["per_archive_crc_sweep"]
    main.extend([
        ("p1_crc_bin_pat", f"{100*crc['binary_base']['cluster_max']['overall']['patient_sens']:.2f}"),
        ("p1_crc_bin_mel", f"{100*crc['binary_base']['cluster_max']['melanoma']['all_sens']:.2f}"),
        ("p1_crc_bin_tbmel", f"{100*crc['binary_base']['cluster_max']['melanoma']['tier_b_sens']:.2f}"),
        ("p1_crc_r10w1_tbsp", f"{100*crc['head11_rho10_w1']['cluster_max']['tier_b']['spec']:.2f}"),
        ("p1_crc_r10w1_mel", f"{100*crc['head11_rho10_w1']['cluster_max']['melanoma']['all_sens']:.2f}"),
        ("p1_crc_r3_mel", f"{100*crc['head11_rho3_w5']['cluster_max']['melanoma']['all_sens']:.2f}"),
        ("p1_crc_r3_tbmel", f"{100*crc['head11_rho3_w5']['cluster_max']['melanoma']['tier_b_sens']:.2f}"),
        ("p1_crc_r10_pat", f"{100*crc['head11_rho10_w10']['cluster_max']['overall']['patient_sens']:.2f}"),
        ("p1_crc_r10_mel", f"{100*crc['head11_rho10_w10']['cluster_max']['melanoma']['all_sens']:.2f}"),
        ("p1_crc_r10_spec", f"{100*crc['head11_rho10_w10']['cluster_max']['overall']['spec']:.2f}"),
        ("p1_crc_r10_tbsp", f"{100*crc['head11_rho10_w10']['cluster_max']['tier_b']['spec']:.2f}"),
        ("p1_crc_r10_clmp", f"{100*crc['head11_rho10_w10']['cluster_max']['tier_b']['clamped_frac']:.1f}"),
        ("p1_crc_r10_acr_spec", f"{100*crc['head11_rho10_w10']['cluster_max']['acral']['spec']:.2f}"),
    ])
    h11_ov = ep["native"]["cohorts"]["OVERALL"]
    main.extend([
        ("p1_h11_auprc", f"{h11_ov['head11_sum_auprc']:.4f}"),
        ("p1_h11_brier", f"{h11_ov['head11_sum_cal']['brier']:.4f}"),
    ])
    # Straddling FST + pure Cluster-Max DCA
    stf = p1["epidemiological_audits"]["straddling_fst_sensitivity"]
    main.extend([
        ("p1_tb_f13_bin", f"{stf['tier_b_strict_fst_i_iii']['binary_auroc']:.4f}"),
        ("p1_tb_f46_h11", f"{stf['tier_b_strict_fst_iv_vi']['head11_auroc']:.4f}"),
        ("p1_strad_f46_h11", f"{stf['straddling_to_fst_iv_vi']['fst_iv_vi']['head11_auroc']:.4f}"),
    ])
    hs = p1["four_regime_shift"]["head11_unified_shift"]
    lscp_h = hs["label_shift_cp"]["targets"]
    nex_h = hs["nonexchangeable_cp"]
    aci_h = hs["aci_streaming"]
    main.extend([
        ("p1_h11_lscp_ddi2_brier", f"{lscp_h['DDI2']['mlls_brier']:.4f}"),
        ("p1_h11_lscp_ddi_sens", f"{100*lscp_h['DDI']['marginal_lscp_sens']:.2f}"),
        ("p1_h11_lscp_ddi2_sens", f"{100*lscp_h['DDI2']['marginal_lscp_sens']:.2f}"),
        ("p1_h11_lscp_f4_sens", f"{100*lscp_h['FST_IV_VI']['marginal_lscp_sens']:.2f}"),
        ("p1_h11_nex_mra10", f"{100*nex_h['MRA_MIDAS']['ipw_heuristic_10pct']['rho_0.99']['sens_mean']:.2f}"),
        ("p1_h11_nex_pool10", f"{100*nex_h['TIER_B_POOLED']['ipw_heuristic_10pct']['rho_0.99']['sens_mean']:.2f}"),
        ("p1_h11_nex_ddi10", f"{100*nex_h['DDI']['ipw_heuristic_10pct']['rho_0.99']['sens_mean']:.2f}"),
        ("p1_h11_nex_ddi210", f"{100*nex_h['DDI2']['ipw_heuristic_10pct']['rho_0.99']['sens_mean']:.2f}"),
        ("p1_h11_nex_f410", f"{100*nex_h['FST_IV_VI']['ipw_heuristic_10pct']['rho_0.99']['sens_mean']:.2f}"),
        ("p1_h11_gdr_mra", f"{100*aci_h['MRA_MIDAS']['guarded_dr_bank_10pct']['sensitivity_mean']:.2f}"),
        ("p1_h11_gdr_pool", f"{100*aci_h['TIER_B_POOLED']['guarded_dr_bank_10pct']['sensitivity_mean']:.2f}"),
        ("p1_unbiop_tr_n", str(p1["unbiopsied_train_accounting"]["n_train_unbiopsied"])),
        ("p1_unbiop_tr_pct", f"{p1['unbiopsied_train_accounting']['pct_train_unbiopsied']:.1f}%"),
    ])
    bp79 = next(r for r in p1["four_regime_shift"]["beta_pac_accrual_law"] if r["n_cal_mal"] == 79)
    bp78 = next(r for r in p1["four_regime_shift"]["beta_pac_accrual_law"] if r["n_cal_mal"] == 78)
    main.extend([
        ("p1_bp78_over", f"{100*bp78['prob_overshoot_ge99']:.2f}"),
        ("p1_bp79_floor", f"{100*bp79['pac_95_sens_floor']:.2f}"),
        ("p1_bp79_mra_p", str(bp79["patients_mra"])),
        ("p1_bp79_mra_b", str(bp79["biopsies_mra"])),
        ("p1_bp79_ddi_p", str(bp79["patients_ddi"])),
        ("p1_bp79_ddi_b", str(bp79["biopsies_ddi"])),
        ("p1_bp79_f4_p", str(bp79["patients_fst46"])),
        ("p1_bp79_f4_b", str(bp79["biopsies_fst46"])),
        ("p1_bp79_ddi2_p", str(bp79["patients_ddi2"])),
        ("p1_bp79_ddi2_b", str(bp79["biopsies_ddi2"])),
    ])
    pca_pool = oa["draft25_audits"]["lowdim_wcp_sensitivity"]["pca16"]["TIER_B_POOLED"]
    pca_mra = oa["draft25_audits"]["lowdim_wcp_sensitivity"]["pca16"]["MRA_MIDAS"]
    suppl.extend([
        ("st4a_pca_mra_dom", f"{pca_mra['domain_auroc']:.3f}"),
        ("st4a_pca_mra_clmp", f"{100*pca_mra['clamped_frac']:.1f}"),
        ("st4a_pca_pool_sens", f"{100*pca_pool['sensitivity']:.2f}"),
        ("st4a_pca_pool_spec", f"{100*pca_pool['specificity']:.2f}"),
    ])

    opt = p1["epidemiological_audits"]["milk10k_optical_proxy"]
    main.extend([
        ("p1_opt_t4_bin", f"{opt['tone_4']['binary_auroc']:.4f}"),
        ("p1_opt_t4_h11", f"{opt['tone_4']['head11_auroc']:.4f}"),
        ("p1_opt_t5_bin", f"{opt['tone_5']['binary_auroc']:.4f}"),
    ])

    # Phase 2 checks
    p2 = stats["natcomm_phase2"]
    zs2d = p2["zeroshot_encoders_2d"]
    c2a = p2["construct_alignment_2a"]
    dv2b = p2["dual_view_139_2b"]
    cot2c = p2["cot_500_2c"]
    lora = p2["lora_medgemma4b_run2"]
    enc = p2["encoder_baselines_vlm500"]
    pt = p2["paired_hypothesis_tests"]
    ac = p2["abstention_complementarity_phase2"]["head11_rho10"]

    main.extend([
        ("p2_zs_dlp_ovr", f"{zs2d['dermlip_panderm_zeroshot']['native']['overall']['auroc']:.4f}"),
        ("p2_zs_dlp_tb", f"{zs2d['dermlip_panderm_zeroshot']['native']['tier_b']['auroc']:.4f}"),
        ("p2_zs_dlp_f4", f"{zs2d['dermlip_panderm_zeroshot']['native']['fst_iv_vi']['auroc']:.4f}"),
        ("p2_zs_dlp_f4_holm", f"{pt['zs_dermlip_vs_zs_medgemma27b_P1_fst_iv_vi']['delong_holm_p']:.4f}"),
        ("p2_zs_dlp_mg27_holm", f"{pt['zs_dermlip_vs_zs_medgemma27b_P1_overall']['delong_holm_p']:.4f}"),
        ("p2_zs_dfm_ovr", f"{zs2d['dermfm_zero_zeroshot']['native']['overall']['auroc']:.4f}"),
        ("p2_mg27_p3", f"{c2a['medgemma_27b_it']['prompts']['P3_biopsy_orig']['native']['overall']['auroc']:.4f}"),
        ("p2_mg27_p1", f"{c2a['medgemma_27b_it']['prompts']['P1_mal_aligned']['native']['overall']['auroc']:.4f}"),
        ("p2_mg4_p1", f"{c2a['medgemma_4b_it']['prompts']['P1_mal_aligned']['native']['overall']['auroc']:.4f}"),
        ("p2_q32_p1", f"{c2a['qwen2_5_vl_32b']['prompts']['P1_mal_aligned']['native']['overall']['auroc']:.4f}"),
        ("p2_q3_p1", f"{c2a['qwen2_5_vl_3b_instruct']['prompts']['P1_mal_aligned']['native']['overall']['auroc']:.4f}"),
        ("p2_q3_p2", f"{c2a['qwen2_5_vl_3b_instruct']['prompts']['P2_mal_concise']['native']['overall']['auroc']:.4f}"),
        ("p2_q3_p4", f"{c2a['qwen2_5_vl_3b_instruct']['prompts']['P4_mal_abcde']['native']['overall']['auroc']:.4f}"),
        ("p2_q7_p1", f"{c2a['qwen2_5_vl_7b']['prompts']['P1_mal_aligned']['native']['overall']['auroc']:.4f}"),
        ("p2_ll11_p1", f"{c2a['llama_3_2_11b_vision']['prompts']['P1_mal_aligned']['native']['overall']['auroc']:.4f}"),
        ("p2_ll11_json", f"{100*c2a['llama_3_2_11b_vision']['verbalized_mal_json']['native_json_ok_rate']:.1f}"),
        ("p2_lora_ovr", f"{lora['native']['overall']['auroc']:.4f}"),
        ("p2_lora_ta", f"{lora['native']['tier_a']['auroc']:.4f}"),
        ("p2_lora_tb", f"{lora['native']['tier_b']['auroc']:.4f}"),
        ("p2_lora_f4", f"{lora['native']['fst_iv_vi']['auroc']:.4f}"),
        ("p2_lora_acr", f"{lora['native']['acral']['auroc']:.4f}"),
        ("p2_lora_abst", f"{100*lora['split_conformal_5fold']['overall']['abst']:.1f}"),
        ("p2_dfm_lora_ovr", f"{enc['dermfm_zero_lora']['native']['overall']['auroc']:.4f}"),
        ("p2_dlp_lora_ovr", f"{enc['dermlip_panderm_lora']['native']['overall']['auroc']:.4f}"),
        ("p2_dn2_lora_ovr", f"{enc['dinov2_vitb14_lora']['native']['overall']['auroc']:.4f}"),
        ("p2_h11_ovr", f"{enc['head11_rho1']['native']['overall']['auroc']:.4f}"),
        ("p2_h11_tb", f"{enc['head11_rho1']['native']['tier_b']['auroc']:.4f}"),
        ("p2_post25_dlp_f4", f"{p2['post_cutoff_2025_contamination_audit']['models']['dermlip_panderm_zeroshot']['post_2025_fst_iv_vi']['auroc']:.4f}"),
        ("p2_strict_q3_tb_s", f"{100*p2['strict_tierA_to_tierB_conformal']['qwen2_5_vl_3b_instruct_P1']['sens']:.1f}"),
        ("p2_strict_eq_tb_s", f"{100*p2['strict_tierA_to_tierB_conformal']['equal_logit_primary']['sens']:.1f}"),
        ("p2_dv_q32", f"{dv2b['qwen2_5_vl_32b']['P1_mal_aligned']['dual_auroc']:.4f}"),
        ("p2_dv_q32_p", f"{dv2b['qwen2_5_vl_32b']['P1_mal_aligned']['delong_holm_p']:.4f}"),
        ("p2_dv_mg27", f"{dv2b['medgemma_27b_it']['P1_mal_aligned']['dual_auroc']:.4f}"),
        ("p2_dv_mg27_tb", f"{dv2b['medgemma_27b_it']['P1_mal_aligned']['tier_b_dual']:.4f}"),
        ("p2_dv_mg4", f"{dv2b['medgemma_4b_it']['P1_mal_aligned']['dual_auroc']:.4f}"),
        ("p2_cot_q7_p", f"{cot2c['qwen2_5_vl_7b']['delta_cot_vs_direct_overall']['delong_holm_p']:.4f}"),
        ("p2_abst_n", f"{ac['n_abst']}"),
        ("p2_abst_enc", f"{ac['encoder_auroc']:.4f}"),
        ("p2_abst_lora", f"{ac['adjudicators']['medgemma_4b_tierA_lora']['auroc']:.4f}"),
        ("p2_abst_dlp", f"{ac['adjudicators']['dermlip_panderm_zeroshot']['auroc']:.4f}"),
        ("p2_abst_dlp_blend", f"{ac['adjudicators']['dermlip_panderm_zeroshot']['rank_blend_auroc']:.4f}"),
        ("p2_abst_lora_blend", f"{ac['adjudicators']['medgemma_4b_tierA_lora']['rank_blend_auroc']:.4f}"),
    ])
    pt_best = p2["paired_hypothesis_tests_best_prompt"]
    main.extend([
        ("p2_mg27_p4_spec", f"{100*c2a['medgemma_27b_it']['prompts']['P4_mal_abcde']['split_conformal_5fold']['overall']['spec']:.1f}"),
        ("p2_mg27_vsm_spec", f"{100*c2a['medgemma_27b_it']['verbalized_mal_json']['split_conformal_5fold_smoothed']['spec_mean']:.1f}"),
        ("p2_best_dlp_q3_holm", f"{pt_best['zs_dermlip_vs_qwen3b_P2_overall']['delong_holm_p']:.4f}"),
    ])
    for ak, ad in ac["adjudicators"].items():
        suppl.append((f"st3c_{ak}_auc", f"{ad['auroc']:.4f}"))

    # Track 2A: Pure binary-only ablation checks
    bo = p1.get("binary_only_ablation", {})
    if bo.get("available"):
        bm = bo["melanoma_vs_benign"]
        main.extend([
            ("t2a_mal_bin", f"{bo['overall_malignancy_binhead_auroc']:.4f}"),
            ("t2a_ovr_head", f"{bm['OVERALL']['binonly_binhead_auroc']:.4f}"),
            ("t2a_ovr_probe", f"{bm['OVERALL']['binonly_probe11_lmel_auroc']:.4f}"),
            ("t2a_tb_head", f"{bm['TIER_B_EXTERNAL']['binonly_binhead_auroc']:.4f}"),
            ("t2a_tb_probe", f"{bm['TIER_B_EXTERNAL']['binonly_probe11_lmel_auroc']:.4f}"),
            ("t2a_clin_head", f"{bm['CLINICAL_ONLY']['binonly_binhead_auroc']:.4f}"),
            ("t2a_clin_probe", f"{bm['CLINICAL_ONLY']['binonly_probe11_lmel_auroc']:.4f}"),
        ])
        for ck in ["OVERALL", "TIER_A_INTERNAL", "TIER_B_EXTERNAL", "CLINICAL_ONLY", "FST_I_III", "FST_IV_VI", "ACRAL_GLABROUS"]:
            suppl.append((f"st6a_{ck}_h", f"{bm[ck]['binonly_binhead_auroc']:.4f}"))
            suppl.append((f"st6a_{ck}_p", f"{bm[ck]['binonly_probe11_lmel_auroc']:.4f}"))

    # Track 2B: MedGemma-4B resolution & modality-string parity checks
    r2b = p2.get("medgemma4b_res_mod_parity_2b", {})
    if r2b.get("available"):
        rc = r2b["conditions"]
        main.extend([
            ("t2b_lora256_ovr", f"{rc['lora_mg4_256']['native']['overall']['auroc']:.4f}"),
            ("t2b_lora448fm_ovr", f"{rc['lora_mg4_448_fixedmod']['native']['overall']['auroc']:.4f}"),
            ("t2b_lora448fm_tb", f"{rc['lora_mg4_448_fixedmod']['native']['tier_b']['auroc']:.4f}"),
            ("t2b_lora448fm_f4", f"{rc['lora_mg4_448_fixedmod']['native']['fst_iv_vi']['auroc']:.4f}"),
            ("t2b_zs256_ovr", f"{rc['zs_mg4_256']['native']['overall']['auroc']:.4f}"),
        ])
        for ck in ["zs_mg4_256", "zs_mg4_448", "zs_mg4_768_fixedmod", "lora_mg4_256", "lora_mg4_448_fixedmod"]:
            suppl.append((f"st6b_{ck}_ovr", f"{rc[ck]['native']['overall']['auroc']:.4f}"))

    return main, suppl, ci_checks_tex


def main() -> int:
    stats = json.loads((PROCESSED_DIR / "paper_stats_verified.json").read_text(encoding="utf-8"))
    md_text = (PAPER_DIR / "manuscript.md").read_text(encoding="utf-8")
    tex_text = (PAPER_DIR / "manuscript.tex").read_text(encoding="utf-8")
    suppl_tex = (PAPER_DIR / "supplementary.tex").read_text(encoding="utf-8")
    bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")

    title_line = md_text.splitlines()[0].lstrip("#").strip()
    title_wc = _word_count(title_line)
    abstract_txt = _extract_md_section(md_text, "Abstract", ["Introduction"])
    abstract_wc = _word_count(abstract_txt)
    intro_txt = _extract_md_section(md_text, "Introduction", ["Results"])
    results_txt = _extract_md_section(md_text, "Results", ["Discussion"])
    disc_txt = _extract_md_section(md_text, "Discussion", ["Methods"])
    methods_md = _extract_md_section(md_text, "Methods", ["Tables"])
    main_wc = _word_count(intro_txt) + _word_count(results_txt) + _word_count(disc_txt)

    main_checks, suppl_checks, ci_checks_tex = _build_expected_checks(stats)
    missing_md = [(lbl, val) for lbl, val in main_checks if val not in md_text]
    tex_norm = tex_text.replace(r"\%", "%").replace("$-", "−").replace("$+", "+")
    missing_tex = [
        (lbl, val)
        for lbl, val in (main_checks + ci_checks_tex)
        if val not in tex_norm and val.replace("−", "-") not in tex_norm
    ]
    suppl_norm = suppl_tex.replace(r"\%", "%").replace("$-", "−").replace("$+", "+")
    missing_suppl = [
        (lbl, val)
        for lbl, val in suppl_checks
        if val not in suppl_norm and val.replace("−", "-") not in suppl_norm
    ]

    # Exact structural assertions on Tables & Declarations
    struct_fails: list[str] = []
    if "16 / 542" not in tex_text:
        struct_fails.append("Table 1b missing Clinical-only 16 / 542")
    if "96.26 / 95.91" not in tex_text or "98.84 / 98.70" not in tex_text:
        struct_fails.append("Table 1c missing 2x2 factorial Head-11 rho=10,w=1 or Binary w=10 row")
    if "Patient and public involvement." not in tex_text:
        struct_fails.append("Declarations missing Patient and public involvement")
    if "Funding." not in tex_text:
        struct_fails.append("Declarations missing Funding statement")
    if "Proposition 1" not in suppl_tex:
        struct_fails.append("Supplementary Note 1 missing Proposition 1 proof")
    if "0.7341" not in suppl_tex:
        struct_fails.append("Suppl Table 2a missing DDI-2 Head-11 0.7341")
    # Verify LoRA adapter_config.json hyperparameter parity & forbid stale artifacts
    adapter_cfg_p = PROCESSED_DIR / "natcomm_phase2_outputs" / "medgemma4b_tierA_lora_best" / "adapter_config.json"
    if adapter_cfg_p.exists():
        acfg = json.loads(adapter_cfg_p.read_text(encoding="utf-8"))
        if abs(float(acfg.get("lora_dropout", 0.0)) - 0.05) < 1e-6:
            if "zero dropout" in tex_text.lower() or "dropout 0.05" not in tex_text.lower():
                struct_fails.append("LoRA MedGemma-4B dropout mismatch against adapter_config.json (0.05)")
    if "colab training log" in tex_text.lower():
        struct_fails.append("Stale 'Colab training log' phrase in manuscript.tex")
    # Verify Extended Data Table 1 FST column sums directly from manuscript.tex
    ed_rows = re.findall(r"&\s*(\d[\d,]*)\s*&\s*(\d[\d,]*)\s*&\s*(\d[\d,]*)(?:\$\^\{c\}\$)?\s*\\\\", tex_text)
    if len(ed_rows) >= 7:
        c1 = sum(int(r[0].replace(",", "")) for r in ed_rows[:7])
        c2 = sum(int(r[1].replace(",", "")) for r in ed_rows[:7])
        c3 = sum(int(r[2].replace(",", "")) for r in ed_rows[:7])
        if (c1, c2, c3) != (2779, 495, 8051):
            struct_fails.append(f"Extended Data Table 1 FST column sums mismatch: {(c1, c2, c3)} != (2779, 495, 8051)")

    # Check raw markdown leaks (** or backticks) inside LaTeX files
    md_leaks_tex: list[str] = []
    for fname, txt in [("manuscript.tex", tex_text), ("supplementary.tex", suppl_tex)]:
        for idx, line in enumerate(txt.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("%"):
                continue
            if "**" in line:
                md_leaks_tex.append(f"{fname}:{idx} raw '**'")
            if re.search(r"(?<!`)`[^`]+`(?!`)", line):
                md_leaks_tex.append(f"{fname}:{idx} raw backtick")
    if md_leaks_tex:
        struct_fails.extend(md_leaks_tex)

    unescaped_pct_lines = []
    for fname, txt in [("manuscript.tex", tex_text), ("supplementary.tex", suppl_tex)]:
        for idx, line in enumerate(txt.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("%"):
                continue
            if re.search(r"(?<!\\)%", line):
                unescaped_pct_lines.append((f"{fname}:{idx}", stripped[:100]))

    pending_hits = {
        "manuscript.md": len(re.findall(r"\bpending\b", md_text, re.IGNORECASE)),
        "manuscript.tex": len(re.findall(r"\bpending\b", tex_text, re.IGNORECASE)),
    }
    zero_pending_ok = all(v == 0 for v in pending_hits.values())

    forbidden_tokens = [
        "parquet", "v2_dermfm_zero", "rag_scribe", "src_key_padding_mask",
        "_prep_image_fast", "np.quantile", "localhost:11434", "ARM1_", "ARM2_", "ARM3_", "ARM4_",
        "only_underpowered_below", "internal_clinical_protocol_fallback", "mal_oth",
        "LOW_RISK_MONITOR", "paper_stats_verified.json", "FastAPI", "MedSAM", "MONET",
        "MixStyle", "Llama 3.1", "ChromaDB", "FAISS", ".py", "scripts/", "backend/", "data/processed/",
        "q_proj", "malignancy_prob_pct",
    ]
    tex_body = _extract_tex_between(tex_text, r"\\begin\{document\}", r"\\bibliographystyle")
    leaks_tex = [t for t in forbidden_tokens if t in tex_body]
    md_body = "\n".join([abstract_txt, intro_txt, results_txt, disc_txt, methods_md])
    leaks_md = [t for t in forbidden_tokens if t in md_body]

    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))
    cite_blocks = re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex_text)
    cited_keys = {k.strip() for blk in cite_blocks for k in blk.split(",") if k.strip()}
    missing_bib = sorted(cited_keys - bib_keys)
    unused_bib = sorted(bib_keys - cited_keys)

    fig_stems = [
        "fig1_study_design",
        "fig2_transfer_melanoma_dca",
        "fig3_shift_stress_test",
        "fig4_vlm500_benchmark",
    ]
    fig_status = {
        f"{stem}{ext}": ((FIG_DIR / f"{stem}{ext}").exists(), (FIG_DIR / f"{stem}{ext}").stat().st_size if (FIG_DIR / f"{stem}{ext}").exists() else 0)
        for stem in fig_stems
        for ext in (".pdf", ".png")
    }
    pdf_path = PAPER_DIR / "manuscript.pdf"
    suppl_pdf_path = PAPER_DIR / "supplementary.pdf"
    pdf_ok = pdf_path.exists() and pdf_path.stat().st_size > 100000 and suppl_pdf_path.exists() and suppl_pdf_path.stat().st_size > 20000
    pdf_missing_tokens: list[str] = []
    if pdf_ok:
        import pypdf

        reader = pypdf.PdfReader(str(pdf_path))
        pdf_txt = "\n".join((p.extract_text() or "") for p in reader.pages).replace("\u2212", "-").replace("–", "-")
        for tok in [
            "0.8671", "0.8829", "0.8624", "0.1572", "0.6532", "0.8294", "0.5015", "0.6918",
            "0.4370", "0.7402", "16 / 542", "84.97", "15.96", "3.58", "95.71", "98.80",
            "0.8699", "0.8311", "94.80", "97.83", "62.50", "0.9697", "0.0981", "5.56",
            "94.12", "95.99", "166", "250", "309", "311", "447", "477", "722", "864",
            "90.48", "0.7729", "0.7581", "0.8482", "0.7022", "0.6161", "0.7338", "20.6",
            "12.1", "0.4513", "0.8073", "0.9541", "0.6784", "0.8267", "0.8084", "0.7918",
            "0.8603", "52.0", "0.6228", "0.6763", "0.7711", "0.6674", "0.6882", "0.6831",
            "9.4", "10,160", "908", "Patient and public involvement", "Funding.", "Extended Data Table 1",
        ]:
            if tok not in pdf_txt:
                pdf_missing_tokens.append(tok)
        s_reader = pypdf.PdfReader(str(suppl_pdf_path))
        s_txt = "\n".join((p.extract_text() or "") for p in s_reader.pages)
        for stok in [
            "Proposition 1", "0.8311", "0.8699", "0.7341", "98.22", "99.02", "94.80", "18.26",
            "0.9697", "0.7338", "0.7324", "20.6", "12.1", "0.6763", "0.7711", "0.6882", "0.6831",
            "0.8482", "0.921", "33.5", "32.05", "20.77", "250", "311", "477", "864", "0.9494",
            "69.23", "27 Individual Items", "30 Individual Items", "19 Individual Items",
        ]:
            if stok not in s_txt:
                pdf_missing_tokens.append(f"SUPPL:{stok}")
    pdf_extract_ok = pdf_ok and len(pdf_missing_tokens) == 0

    weights_ok = all((WEIGHTS_DIR / w).exists() for w in ["v2_dermfm_zero.pt", "v2_dermlip_panderm.pt", "v2_dinov2_vitb14.pt"])
    n_flash = sum(1 for i in range(120) if json.loads((STUDY_CACHE_DIR / f"CASE_{i:03d}" / "ARM2_FRONTIER_VLM.json").read_text())["model_name"] == "gemini-3.5-flash")
    n_lite = sum(1 for i in range(120) if json.loads((STUDY_CACHE_DIR / f"CASE_{i:03d}" / "ARM2_FLASH_LITE_SUPPLEMENTARY.json").read_text())["model_name"] == "gemini-3.5-flash-lite")
    cache_ok = (n_flash == 120 and n_lite == 120)

    wc_ok = (title_wc <= 18) and (abstract_wc <= 150) and (main_wc <= 4000)
    num_ok = len(missing_md) == 0 and len(missing_tex) == 0 and len(missing_suppl) == 0 and len(struct_fails) == 0
    tex_pct_ok = len(unescaped_pct_lines) == 0
    hygiene_ok = zero_pending_ok and not leaks_tex and not leaks_md
    figs_ok = all(ex and sz > 10000 for ex, sz in fig_status.values())
    all_ok = wc_ok and num_ok and tex_pct_ok and hygiene_ok and (len(missing_bib) == 0) and (len(unused_bib) == 0) and figs_ok and pdf_ok and pdf_extract_ok and weights_ok and cache_ok

    total_checks = len(main_checks) + len(suppl_checks) + len(ci_checks_tex)
    lines = [
        "# Manuscript Consistency Audit Report (Nature Communications Ph1+Ph2)",
        "",
        f"**Overall Status:** {'PASS' if all_ok else 'FAIL'}",
        "",
        "## 1. Word-Count Limits",
        "| Section | Words | Limit | Status |",
        "| :--- | :---: | :---: | :---: |",
        f"| Title | {title_wc} | ≤ 18 | {'PASS' if title_wc <= 18 else 'FAIL'} |",
        f"| Abstract | {abstract_wc} | ≤ 150 | {'PASS' if abstract_wc <= 150 else 'FAIL'} |",
        f"| Main Text (Intro + Results + Discussion) | {main_wc} | ≤ 4,000 | {'PASS' if main_wc <= 4000 else 'FAIL'} |",
        f"| — Introduction | {_word_count(intro_txt)} | — | — |",
        f"| — Results | {_word_count(results_txt)} | — | — |",
        f"| — Discussion | {_word_count(disc_txt)} | — | — |",
        "",
        "## 2. Automated Numeric & Table Verification (`paper_stats_verified.json`)",
        f"- **Checks evaluated (Main + Supplement):** {total_checks} ({len(main_checks)} main + {len(suppl_checks)} supplement)",
        f"- **Numeric mismatches (`manuscript.md`):** {len(missing_md)}",
        f"- **Numeric mismatches (`manuscript.tex`):** {len(missing_tex)}",
        f"- **Numeric mismatches (`supplementary.tex`):** {len(missing_suppl)}",
        f"- **Structural assertions failed:** {len(struct_fails)} {struct_fails if struct_fails else ''}",
    ]
    for lbl, val in missing_md[:20]:
        lines.append(f"  - MISSING MD: `{lbl}` = `{val}`")
    for lbl, val in missing_tex[:20]:
        lines.append(f"  - MISSING TEX: `{lbl}` = `{val}`")
    for lbl, val in missing_suppl[:20]:
        lines.append(f"  - MISSING SUPPL: `{lbl}` = `{val}`")

    lines.extend([
        "",
        "## 3. LaTeX Safety & Prose Hygiene",
        f"- Unescaped `%` lines (`manuscript.tex` & `supplementary.tex`): {len(unescaped_pct_lines)} {'PASS' if tex_pct_ok else 'FAIL'}",
        f"- Pending markers (`md/tex`): {pending_hits['manuscript.md']}/{pending_hits['manuscript.tex']} {'PASS' if zero_pending_ok else 'FAIL'}",
        f"- Code/dropped-module leaks (`tex/md`): {len(leaks_tex)}/{len(leaks_md)} {leaks_tex + leaks_md if (leaks_tex or leaks_md) else ''}",
        "",
        "## 4. BibTeX Citation Integrity",
        f"- Unique `\\cite{{}}` keys: {len(cited_keys)} | `references.bib` entries: {len(bib_keys)} | Missing: {len(missing_bib)} | Unused: {len(unused_bib)} {unused_bib if unused_bib else ''}",
        "",
        "## 5. Publication Figures, PDF & Frozen Artifacts",
        f"- All 4 PDF+PNG figure pairs present: {'PASS' if figs_ok else 'FAIL'}",
        f"- `manuscript.pdf` & `supplementary.pdf`: {'PASS' if pdf_ok else 'FAIL'}",
        f"- PDF text extraction check: {'PASS' if pdf_extract_ok else f'FAIL missing={pdf_missing_tokens}'}",
        f"- Frozen weights present: {'PASS' if weights_ok else 'FAIL'}",
        f"- Study caches (`flash` / `lite`): {n_flash}/120, {n_lite}/120 ({'PASS' if cache_ok else 'FAIL'})",
        "",
    ])

    (PAPER_DIR / "CONSISTENCY_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
