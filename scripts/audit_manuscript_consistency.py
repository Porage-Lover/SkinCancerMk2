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
    """Return (label, exact_formatted_substring) derived strictly from paper_stats_verified.json (Option-A V2)."""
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

    oa = stats["option_a_v2_stats"]
    t1 = oa["table1_matched_749"]
    # Matched 749-row validation temperature scaling + Table 1 core models
    for m_key in ["dermfm_zero_m749", "dermlip_panderm_m749", "dinov2_vitb14_m749", "equal_logit_primary", "val_logistic_stack"]:
        ov = t1[m_key]["cohorts"]["OVERALL"]
        cal = ov["calibration"]
        cs = ov["conformal_site_cal"]
        checks.extend([
            (f"{m_key}_ov_auroc", f"{ov['auroc']:.4f}"),
            (f"{m_key}_ov_auprc", f"{ov['auprc']:.4f}"),
            (f"{m_key}_ov_slope", f"{cal['slope']:.3f}"),
            (f"{m_key}_ov_citl", f"{cal['citl']:.3f}".replace("-", "−")),
            (f"{m_key}_ov_oe", f"{cal['oe_ratio']:.3f}"),
            (f"{m_key}_ov_ece", f"{cal['ece']:.4f}"),
            (f"{m_key}_ov_sens", f"{100*cs['sensitivity']:.2f}"),
            (f"{m_key}_ov_spec", f"{100*cs['specificity']:.2f}"),
        ])

    # Equal-Logit primary subgroup & melanoma floor checks
    eq = t1["equal_logit_primary"]
    for ck in ["TIER_A_INTERNAL", "TIER_B_EXTERNAL", "FST_I_III", "FST_IV_VI", "ACRAL_GLABROUS"]:
        c = eq["cohorts"][ck]
        checks.extend([
            (f"eq_{ck}_auroc", f"{c['auroc']:.4f}"),
            (f"eq_{ck}_spec", f"{100*c['conformal_site_cal']['specificity']:.2f}"),
        ])
    eq_flr = eq["cohorts"]["OVERALL"]["conformal_mel_floor"]
    eq_mel = eq["stratified_melanoma"]
    eq_diag = oa["equal_logit_diagnostics"]
    ak_s = oa["ak_harmonization_sensitivity"]
    checks.extend([
            ("eq_ov_brier", f"{eq['cohorts']['OVERALL']['calibration']['brier']:.4f}"),
        ("eq_mel_base_sens", f"{100*eq_mel['all_melanoma']['baseline_sensitivity']:.2f}%"),
        ("eq_mel_floor_sens", f"{100*eq_mel['all_melanoma']['floor_sensitivity']:.2f}%"),
        ("eq_mel_clin_floor", f"{100*eq_mel['clinical_only']['floor_sensitivity']:.2f}%"),
        ("eq_mel_tb_floor", f"{100*eq_mel['tier_b']['floor_sensitivity']:.2f}%"),
        ("eq_ov_floor_spec", f"{100*eq_flr['specificity']:.2f}"),
        ("eq_ov_floor_ref", f"{100*eq_flr['referral_burden']:.2f}%"),
        ("eq_tier_a_197_auc", f"{eq_diag['vlm500_tier_a_197_auroc']:.4f}"),
        ("eq_acral_min_score", f"{eq_diag['acral_113_lowest_3_malignant_p_eq'][0]:.4f}"),
        ("eq_milk10k_paired_auc", f"{eq_diag['milk10k_paired_68_auroc']:.4f}"),
        ("eq_nested48_paired_auc", f"{eq_diag['nested_48_paired_auroc']:.4f}"),
        ("ak_sens_ddi_harm", f"{ak_s['ddi']['equal_logit_auroc_harmonized_ak1']:.4f}"),
        ("ak_sens_ddi2_harm", f"{ak_s['ddi2']['equal_logit_auroc_harmonized_ak1']:.4f}"),
        ("ak_sens_tb_harm", f"{ak_s['TIER_B_EXTERNAL']['equal_logit_auroc_harmonized_ak1']:.4f}"),
        ("t1_boot_holm_ov", f"{oa['equal_logit_vs_dermfm_cluster_boot_holm_p']['OVERALL']:.4f}"),
        ("t1_boot_holm_tb", f"{oa['equal_logit_vs_dermfm_cluster_boot_holm_p']['TIER_B_EXTERNAL']:.4f}"),
        ("m3_ta_mel_sens", f"{100*oa['melanoma_floor_isolation_sensitivity']['tier_a_only_n127']['melanoma_all_sensitivity']:.2f}%"),
        ("m3_pa_tb_spec", f"{100*oa['melanoma_floor_isolation_sensitivity']['strict_per_archive']['tier_b_specificity']:.2f}%"),
        ("v500_sv_eq_ov", f"{oa['vlm500_single_view_equal_logit_sensitivity']['OVERALL_500']['single_view_auroc']:.4f}"),
        ("v500_sv_eq_p139", f"{oa['vlm500_single_view_equal_logit_sensitivity']['PAIRED_139']['single_view_auroc']:.4f}"),
        ("qwen32b_5tok_median", "99.9993%"),
        ("d25_dv_boot_q7", f"{oa['draft25_audits']['dualview_paired139_boot_and_nested48']['cluster_boot_holm_p']['qwen2_5_vl_7b']:.4f}"),
        ("d25_dv_boot_mg4", f"{oa['draft25_audits']['dualview_paired139_boot_and_nested48']['cluster_boot_holm_p']['medgemma_4b_it']:.4f}"),
        ("d25_n48_q7", f"{oa['draft25_audits']['dualview_paired139_boot_and_nested48']['nested_48_matched']['qwen2_5_vl_7b']['dual_view_auroc']:.4f}"),
        ("d25_n48_mg4", f"{oa['draft25_audits']['dualview_paired139_boot_and_nested48']['nested_48_matched']['medgemma_4b_it']['dual_view_auroc']:.4f}"),
        ("d25_lowdim_ddi_auc", f"{oa['draft25_audits']['lowdim_wcp_sensitivity']['logits3']['DDI']['domain_auroc']:.3f}"),
        ("d25_lowdim_ddi2_auc", f"{oa['draft25_audits']['lowdim_wcp_sensitivity']['logits3']['DDI2']['domain_auroc']:.3f}"),
        ("d25_lowdim_mra_sens", f"{100*oa['draft25_audits']['lowdim_wcp_sensitivity']['logits3']['MRA_MIDAS']['sensitivity']:.2f}%"),
        ("d25_oof_temp_q32_brier", f"{oa['draft25_audits']['vlm500_oof_temp_and_platt_cal']['qwen2_5_vl_32b']['oof_temp_brier']:.4f}"),
        ("d25_ddi_m749_masked", f"{oa['draft25_audits']['missing_metadata_m749']['ddi']['masked_mal_median']:.4f}"),
        ("d25_bald_eq_05_spec", f"{100*oa['draft25_audits']['bald_single_archive_order_stat']['equal_logit_primary']['sweep']['0.05']['exact_Sk']['specificity']:.2f}%"),
        ("d25_ddi_fst46_unclmp_spec", f"{100*oa['draft25_audits']['fst_iv_vi_per_archive_clamping']['ddi']['specificity']:.2f}%"),
        ("d25_ddi_binom_p", f"{oa['draft25_audits']['ddi_per_archive_fn_binom_p']:.3f}"),
        ("d26_clin_wcp_ddi_auc", f"{oa['draft25_audits']['lowdim_wcp_sensitivity']['logits3_clinical_only']['DDI']['domain_auroc']:.3f}"),
        ("d26_clin_wcp_ddi2_auc", f"{oa['draft25_audits']['lowdim_wcp_sensitivity']['logits3_clinical_only']['DDI2']['domain_auroc']:.3f}"),
        ("d26_clin_wcp_ddi_pinf", f"{oa['draft25_audits']['lowdim_wcp_sensitivity']['logits3_clinical_only']['DDI']['median_p_inf_mal']:.4f}"),
        ("d26_clin_wcp_ddi2_pinf", f"{oa['draft25_audits']['lowdim_wcp_sensitivity']['logits3_clinical_only']['DDI2']['median_p_inf_mal']:.4f}"),
        ("d26_cal_bcc", f"{oa['draft25_audits']['draft26_verifications']['cal_malignant_dx11']['bcc']}/{oa['draft25_audits']['draft26_verifications']['cal_malignant_total']:,}"),
        ("d26_ddi2_stream_citl", f"{oa['draft25_audits']['draft26_verifications']['equal_logit_tier_b_caltest_citl']['DDI2']:.3f}".replace("-", "−")),
    ])

    # Extended Data Table 1 per-dataset raw accounting
    ds_raw = da["by_dataset_raw"]
    for dsk in ["milk10k", "bald", "derm7pt", "pad_ufes_20", "mra_midas", "ddi", "ddi2"]:
        row = ds_raw[dsk]
        checks.extend([
            (f"ed1_{dsk}_n", f"{row['n_lesions']:,}"),
            (f"ed1_{dsk}_pat", f"{row['n_patients']:,}"),
            (f"ed1_{dsk}_biop", f"{row['biopsy_proven_pct']:.1f}"),
            (f"ed1_{dsk}_mal", f"{row['malignant_pct']:.1f}"),
        ])
    checks.extend([
        ("ed1_tot_fst13", f"{tr['fst_strata']['FST_I_III']:,}"),
        ("ed1_tot_fst46", f"{tr['fst_strata']['FST_IV_VI']:,}"),
        ("ed1_tot_fstunk", f"{tr['fst_strata']['UNKNOWN_FST']:,}"),
    ])

    # Equal-Logit prevalence-adjusted DCA
    dca = oa["equal_logit_dca"]["overall_by_prev"]
    sub_dca = oa["equal_logit_dca"]["subgroup_10pct_pt10"]
    checks.extend([
        ("dca_2p_05_base", f"{dca['2pct']['pt_05']['conformal_base_nb']:.4f}".replace("-", "−")),
        ("dca_2p_05_flr", f"{dca['2pct']['pt_05']['conformal_mel_floor_nb']:.4f}".replace("-", "−")),
        ("dca_2p_05_prior", f"+{dca['2pct']['pt_05']['prior_shift_cal_nb']:.4f}"),
        ("dca_5p_05_base", f"+{dca['5pct']['pt_05']['conformal_base_nb']:.4f}"),
        ("dca_10p_10_base", f"+{dca['10pct']['pt_10']['conformal_base_nb']:.4f}"),
        ("dca_10p_10_flr", f"+{dca['10pct']['pt_10']['conformal_mel_floor_nb']:.4f}"),
        ("dca_20p_20_base", f"+{dca['20pct']['pt_20']['conformal_base_nb']:.4f}"),
        ("dca_tb_10_base", f"+{sub_dca['TIER_B_EXTERNAL']['base_nb']:.4f}"),
        ("dca_fst_10_base", f"+{sub_dca['FST_IV_VI']['base_nb']:.4f}"),
    ])

    # Shift-adaptation stress-test checks
    sc = stats["shift_conformal_adaptation"]
    wm = sc["wcp_by_target"]["MRA_MIDAS"]
    fb_p = sc["online_aci_feedback_regimes"]["TIER_B_POOLED"]
    eg = sc["ess_gated_dr_aci_by_target"]
    checks.extend([
        ("wcp_mra_sens", f"{100*wm['wcp_label_free']['sensitivity']:.2f}"),
        ("wcp_mra_spec", f"{100*wm['wcp_label_free']['specificity']:.2f}"),
        ("wcp_mra_pinf", f"{wm['median_p_inf']:.4f}"),
        ("wcp_mra_pinf_mal", f"{stats['draft15_forensic_audits']['wcp_stratum_malignant_p_inf_audit']['MRA_MIDAS']['median_p_inf_stratum_mal']:.4f}"),
        ("wcp_mra_c10_pinf", f"{stats['draft15_forensic_audits']['mra_midas_c_reg_sensitivity']['C_1.0']['median_p_inf_all']:.4f}"),
        ("aci_naive_pooled", f"{100*fb_p['naive_selective']['sensitivity_mean']:.2f}"),
        ("aci_ipw10_pooled", f"{100*fb_p['ipw_audit_10pct']['sensitivity_mean']:.2f}"),
        ("vovk_pooled_10_sens", f"{100*eg['TIER_B_POOLED']['routed']['audit_10pct']['sensitivity_mean']:.2f}"),
        ("vovk_ddi_10_sens", f"{100*eg['DDI']['routed']['audit_10pct']['sensitivity_mean']:.2f}"),
        ("vovk_ddi2_10_sens", f"{100*eg['DDI2']['routed']['audit_10pct']['sensitivity_mean']:.2f}"),
        ("vovk_ddi2_10_frz", f"{eg['DDI2']['routed']['audit_10pct']['q1_max_consecutive_freeze_mean']:.1f}"),
    ])

    # VLM-500 & Nested 120 checks (canonical Equal-Logit primary source)
    v_oa = oa["vlm500_vs_equal_logit_primary"]
    ov5 = v_oa["OVERALL_500"]
    tb3 = v_oa["TIER_B_EXTERNAL_303"]
    f218 = v_oa["FST_IV_VI_218"]
    a113 = v_oa["ACRAL_113"]
    n120 = v_oa["NESTED_120"]
    hp = oa["vlm500_primary_logprob_holm_p"]
    checks.extend([
        ("v500_eq_ov_auc", f"{ov5['equal_logit_primary']['auroc']:.4f}"),
        ("v500_q3_ov_auc", f"{ov5['qwen2_5_vl_3b_instruct_logprob']['auroc']:.4f}"),
        ("v500_q7_ov_auc", f"{ov5['qwen2_5_vl_7b_logprob']['auroc']:.4f}"),
        ("v500_q32_ov_auc", f"{ov5['qwen2_5_vl_32b_logprob']['auroc']:.4f}"),
        ("v500_mg4_ov_auc", f"{ov5['medgemma_4b_it_logprob']['auroc']:.4f}"),
        ("v500_mg27_ov_auc", f"{ov5['medgemma_27b_it_logprob']['auroc']:.4f}"),
        ("v500_eq_tb_auc", f"{tb3['equal_logit_primary']['auroc']:.4f}"),
        ("v500_mg4_tb_holm", f"{hp['TIER_B_EXTERNAL_303']['medgemma_4b_it_logprob']:.4f}"),
        ("v500_mg27_tb_holm", f"{hp['TIER_B_EXTERNAL_303']['medgemma_27b_it_logprob']:.4f}"),
        ("v500_mg4_fst_holm", f"{hp['FST_IV_VI_218']['medgemma_4b_it_logprob']:.4f}"),
        ("v500_q7_acr_auc", f"{a113['qwen2_5_vl_7b_logprob']['auroc']:.4f}"),
        ("v500_mg27_acr_auc", f"{a113['medgemma_27b_it_logprob']['auroc']:.4f}"),
        ("v500_eq_n120_auc", f"{n120['equal_logit_primary']['auroc']:.4f}"),
        ("v500_gem_n120_auc", f"{n120['gemini_3_5_flash_verbal']['auroc']:.4f}"),
        ("v500_gem_n120_holm", f"{hp['NESTED_120']['gemini_3_5_flash_verbal']:.4f}"),
    ])

    # Dual-view paired-139 & harmonized matched-749 safeguards
    dv = stats["vlm500_benchmark"]["paired_139_dualview_ablation"]["models"]
    d25 = oa["draft25_audits"]
    checks.extend([
        ("dv_q7_dv", f"{dv['qwen2_5_vl_7b']['dual_view_auroc']:.4f}"),
        ("dv_mg4_dv", f"{dv['medgemma_4b_it']['dual_view_auroc']:.4f}"),
        ("abl_ddi_masked_m749", f"{d25['missing_metadata_m749']['ddi']['masked_mal_median']:.4f}"),
        ("vovk_bald10_spec_m749", f"{100*d25['bald_single_archive_order_stat']['dermfm_zero_m749']['sweep']['0.10']['exact_Sk']['specificity']:.2f}"),
    ])
    return checks


def main() -> int:
    stats = json.loads((PROCESSED_DIR / "paper_stats_verified.json").read_text(encoding="utf-8"))
    md_text = (PAPER_DIR / "manuscript.md").read_text(encoding="utf-8")
    tex_text = (PAPER_DIR / "manuscript.tex").read_text(encoding="utf-8")
    bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")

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
        if re.search(r"(?<!\\)%", line):
            if stripped.endswith("{%") or stripped.endswith(r"\end{tabular}%"):
                if not re.search(r"(?<!\\)%", line[:-1]):
                    continue
            unescaped_pct_lines.append((idx, stripped[:120]))

    # 4. Zero PENDING & zero repo/code token leaks anywhere in manuscript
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
    ]
    tex_body = _extract_tex_between(tex_text, r"\\begin\{document\}", r"\\bibliographystyle")
    leaks_tex = [t for t in forbidden_tokens if t in tex_body]
    md_body = "\n".join([abstract_txt, intro_txt, results_txt, disc_txt, methods_md])
    leaks_md = [t for t in forbidden_tokens if t in md_body]

    # 5. BibTeX citation verification (ZERO missing, ZERO unused)
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))
    cite_blocks = re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex_text)
    cited_keys = {k.strip() for blk in cite_blocks for k in blk.split(",") if k.strip()}
    missing_bib = sorted(cited_keys - bib_keys)
    unused_bib = sorted(bib_keys - cited_keys)

    # 6. Figures, PDF, weights & caches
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
        try:
            import pypdf

            reader = pypdf.PdfReader(str(pdf_path))
            pdf_txt = "\n".join((p.extract_text() or "") for p in reader.pages)
            pdf_txt_norm = pdf_txt.replace("\u2212", "-").replace("–", "-")
            for tok in [
                "0.8671", "-1.047", "0.1600", "79.77%", "94.22%", "17.65%", "95.99", "32.71",
                "95.22", "19.92", "1.14", "0.0060", "0.1079", "96.64", "97.50", "89.60%", "3.58%",
                "97.86", "0.0379", "0.0804", "0.2337", "0.975", "0.984", "0.821", "0.890",
                "0.0682", "0.0809", "93.79%", "0.9494", "69.23%", "610/1,121", "-3.013",
                "0.8446", "0.8436", "0.7315", "0.6224", "0.0285", "0.0220", "0.0010",
                "0.5127", "0.5567", "0.5637", "0.0800", "0.4885", "0.4533", "0.2480",
                "0.9382", "0.0284", "0.8636", "0.7302", "99.9993%", "10,160", "8,051",
                "Extended Data Table 1",
            ]:
                if tok not in pdf_txt_norm:
                    pdf_missing_tokens.append(tok)
            if "Table 4: Extended Data Table 1" in pdf_txt_norm or "safety-guaranteed" in pdf_txt_norm.lower() or "non-Mondrian" in pdf_txt_norm or "0.1039" in pdf_txt_norm or "omitting bare uppercase" in pdf_txt_norm:
                pdf_missing_tokens.append("REGRESSION_FOUND_IN_PDF")
            s_reader = pypdf.PdfReader(str(suppl_pdf_path))
            s_txt = "\n".join((p.extract_text() or "") for p in s_reader.pages)
            if "omitting bare uppercase" in s_txt:
                pdf_missing_tokens.append("SUPPL:REGRESSION_BARE_UPPERCASE")
            for stok in ["0.8436", "0.5829", "0.2480", "0.0192", "0.975", "0.984", "0.821", "0.890", "0.0682", "0.0809", "0.8027", "93.79", "99.9966%", "99.8393%", "61.81", "0.8965", "89.60", "3.58", "STARD-AI Checklist (30 Items)", "TRIPOD-LLM Checklist (19 Items)"]:
                if stok not in s_txt:
                    pdf_missing_tokens.append(f"SUPPL:{stok}")
        except Exception as exc:
            pdf_missing_tokens.append(f"pypdf_error:{exc}")
    pdf_extract_ok = pdf_ok and len(pdf_missing_tokens) == 0

    weights_ok = all((WEIGHTS_DIR / w).exists() for w in ["v2_dermfm_zero.pt", "v2_dermlip_panderm.pt", "v2_dinov2_vitb14.pt"])
    n_flash = sum(1 for i in range(120) if json.loads((STUDY_CACHE_DIR / f"CASE_{i:03d}" / "ARM2_FRONTIER_VLM.json").read_text())["model_name"] == "gemini-3.5-flash")
    n_lite = sum(1 for i in range(120) if json.loads((STUDY_CACHE_DIR / f"CASE_{i:03d}" / "ARM2_FLASH_LITE_SUPPLEMENTARY.json").read_text())["model_name"] == "gemini-3.5-flash-lite")
    cache_ok = (n_flash == 120 and n_lite == 120)

    wc_ok = (title_wc <= 18) and (abstract_wc <= 150) and (main_wc <= 4000)
    num_ok = len(missing_md) == 0 and len(missing_tex) == 0
    tex_pct_ok = len(unescaped_pct_lines) == 0
    hygiene_ok = zero_pending_ok and not leaks_tex and not leaks_md
    figs_ok = all(ex and sz > 10000 for ex, sz in fig_status.values())
    all_ok = wc_ok and num_ok and tex_pct_ok and hygiene_ok and (len(missing_bib) == 0) and (len(unused_bib) == 0) and figs_ok and pdf_ok and pdf_extract_ok and weights_ok and cache_ok

    lines = [
        "# Manuscript Consistency Audit Report (Option-A V2)",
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
        f"- Pending markers (`md/tex`): {pending_hits['manuscript.md']}/{pending_hits['manuscript.tex']} {'PASS' if zero_pending_ok else 'FAIL'}",
        f"- Code/dropped-module leaks (`tex/md`): {len(leaks_tex)}/{len(leaks_md)} {leaks_tex + leaks_md if (leaks_tex or leaks_md) else ''}",
        "",
        "## 4. BibTeX Citation Integrity",
        f"- Unique `\\cite{{}}` keys: {len(cited_keys)} | `references.bib` entries: {len(bib_keys)} | Missing: {len(missing_bib)} | Unused: {len(unused_bib)} {unused_bib if unused_bib else ''}",
        "",
        "## 5. Publication Figures, PDF & Frozen Artifacts",
        f"- All 4 PDF+PNG figure pairs present: {'PASS' if figs_ok else 'FAIL'}",
        f"- `manuscript.pdf`: {'PASS' if pdf_ok else 'FAIL'} ({pdf_path.stat().st_size if pdf_path.exists() else 0:,} bytes)",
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
