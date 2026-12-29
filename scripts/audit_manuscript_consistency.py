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


def _build_expected_checks(stats: dict[str, Any]) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (main_checks, suppl_checks, tex_only_checks) derived strictly from final_freeze paper_stats_verified.json."""
    main: list[tuple[str, str]] = []
    suppl: list[tuple[str, str]] = []
    tex_only: list[tuple[str, str]] = []

    da = stats["dataset_accounting"]
    tr = da["total_raw"]
    main.extend([
        ("raw_total_rows", f"{da['raw_total_rows']:,}"),
        ("clean_eval_total_rows", f"{da['clean_eval_total_rows']:,}"),
        ("raw_total_patients", f"{tr['n_patients']:,}"),
        ("raw_biopsy_pct", f"{tr['biopsy_proven_pct']:.1f}%"),
        ("raw_malignant_pct", f"{tr['malignant_pct']:.1f}%"),
        ("pretraining_overlaps_stems", str(da["overlap_stems_loaded"])),
        ("oos_excluded_from_test", str(da["oos_excluded_from_test"])),
        ("ddi_unk_fst", "241"),
    ])

    oa = stats["option_a_v2_stats"]
    t1 = oa["table1_matched_749"]
    p1 = stats["natcomm_phase1"]
    p2 = stats["natcomm_phase2"]
    ff = stats["final_freeze"]

    # Primary Head-11 & comparison baselines
    ep = p1["subspace_collapse"]["endpoints"]
    h11_ov = ep["native"]["cohorts"]["OVERALL"]
    main.extend([
        ("h11_ov_auroc", f"{h11_ov['head11_sum']:.4f}"),
        ("h11_ov_auprc", f"{h11_ov['head11_sum_auprc']:.4f}"),
        ("h11_ov_brier", f"{h11_ov['head11_sum_cal']['brier']:.4f}"),
        ("h11_ov_ece", f"{h11_ov['head11_sum_cal']['ece']:.4f}"),
        ("h11_f4_auroc", f"{ep['native']['cohorts']['FST_IV_VI']['head11_sum']:.4f}"),
        ("h11_acr_auroc", f"{ep['native']['cohorts']['ACRAL_GLABROUS']['head11_sum']:.4f}"),
        ("eq_ov_auroc", f"{t1['equal_logit_primary']['cohorts']['OVERALL']['auroc']:.4f}"),
        ("ep_ak0_bin", f"{ep['harmonized_ak0_invasive']['cohorts']['OVERALL']['binary_p_mal']:.4f}"),
        ("ep_ak0_h11", f"{ep['harmonized_ak0_invasive']['cohorts']['OVERALL']['head11_sum']:.4f}"),
        ("ep_ak0_m7_h11", f"{ep['harmonized_ak0_invasive']['macro_7archive']['head11_sum']:.4f}"),
    ])
    for ck in ("OVERALL", "TIER_A_INTERNAL", "TIER_B_EXTERNAL", "FST_I_III", "FST_IV_VI", "ACRAL_GLABROUS"):
        for mk in ("dermfm_zero_m749", "dermlip_panderm_m749", "dinov2_vitb14_m749", "equal_logit_primary", "val_logistic_stack"):
            suppl.append((f"st1a_{mk}_{ck}_auc", f"{t1[mk]['cohorts'][ck]['auroc']:.4f}"))
        h11_sc = ff["suppl_table1a_head11_site_cal"][ck]
        suppl.extend([
            (f"st1a_h11_{ck}_sens", f"{100*h11_sc['sens']:.2f}"),
            (f"st1a_h11_{ck}_spec", f"{100*h11_sc['spec']:.2f}"),
            (f"st1a_h11_{ck}_abst", f"{100*h11_sc['abst']:.2f}"),
        ])

    # 5-arm causal ablation (uniform n=746 T* & symmetric MC-5 probes)
    ca = ff["five_arm_causal_ablation"]["arms"]
    for ck in ("OVERALL", "TIER_A_INTERNAL", "TIER_B_EXTERNAL", "CLINICAL_ONLY", "FST_I_III", "FST_IV_VI", "ACRAL_GLABROUS"):
        dc = ca["cotrained_v2"]["melanoma_vs_benign"][ck]
        da0 = ca["arm0_pure_binary"]["melanoma_vs_benign"][ck]
        da1 = ca["arm1_binary_concepts"]["melanoma_vs_benign"][ck]
        da2 = ca["arm2_mel_weighted_binary"]["melanoma_vs_benign"][ck]
        da3 = ca["arm3_biopsy_only_head11"]["melanoma_vs_benign"][ck]
        main.extend([
            (f"ca_cotr_{ck}_bin", f"{dc['bin_auroc']:.4f}"),
            (f"ca_cotr_{ck}_h11", f"{dc['head11_lmel_auroc']:.4f}"),
        ])
        tex_only.extend([
            (f"t1b_ci_{ck}_bin", f"{dc['bin_ci'][0]:.4f}--{dc['bin_ci'][1]:.4f}"),
            (f"t1b_ci_{ck}_h11", f"{dc['head11_lmel_ci'][0]:.4f}--{dc['head11_lmel_ci'][1]:.4f}"),
        ])
        suppl.extend([
            (f"st6a_a0_{ck}_bin", f"{da0['bin_auroc']:.4f}"),
            (f"st6a_a0_{ck}_mc5", f"{da0['mc5_probe_auroc']:.4f}"),
            (f"st6a_a1_{ck}_mc5", f"{da1['mc5_probe_auroc']:.4f}"),
            (f"st6a_a2_{ck}_bin", f"{da2['bin_auroc']:.4f}"),
            (f"st6a_a2_{ck}_mc5", f"{da2['mc5_probe_auroc']:.4f}"),
            (f"st6a_a3_{ck}_h11", f"{da3['head11_lmel_auroc']:.4f}"),
        ])
    main.extend([
        ("ca_a0_ovr_mc5", f"{ca['arm0_pure_binary']['melanoma_vs_benign']['OVERALL']['mc5_probe_auroc']:.4f}"),
        ("ca_a0_tb_mc5", f"{ca['arm0_pure_binary']['melanoma_vs_benign']['TIER_B_EXTERNAL']['mc5_probe_auroc']:.4f}"),
        ("ca_a0_clin_mc5", f"{ca['arm0_pure_binary']['melanoma_vs_benign']['CLINICAL_ONLY']['mc5_probe_auroc']:.4f}"),
        ("ca_a1_ovr_mc5", f"{ca['arm1_binary_concepts']['melanoma_vs_benign']['OVERALL']['mc5_probe_auroc']:.4f}"),
        ("ca_a2_mal_ovr", f"{ca['arm2_mel_weighted_binary']['malignancy_auroc']['OVERALL']['bin_auroc']:.4f}"),
        ("ca_a3_ovr_h11", f"{ca['arm3_biopsy_only_head11']['melanoma_vs_benign']['OVERALL']['head11_lmel_auroc']:.4f}"),
        ("ca_a3_tb_h11", f"{ca['arm3_biopsy_only_head11']['melanoma_vs_benign']['TIER_B_EXTERNAL']['head11_lmel_auroc']:.4f}"),
    ])

    # Severity CRC & Exact Dunn 100-draw
    crc = p1["severity_crc_and_patient_cluster"]["per_archive_crc_sweep"]
    dunn = ff["exact_dunn_100draw"]
    main.extend([
        ("crc_r10w1_mel", f"{100*crc['head11_rho10_w1']['cluster_max']['melanoma']['all_sens']:.2f}"),
        ("crc_r10w10_mel", f"{100*crc['head11_rho10_w10']['cluster_max']['melanoma']['all_sens']:.2f}"),
        ("crc_r10w10_spec", f"{100*crc['head11_rho10_w10']['cluster_max']['overall']['spec']:.2f}"),
        ("crc_r10w10_tbsp", f"{100*crc['head11_rho10_w10']['cluster_max']['tier_b']['spec']:.2f}"),
        ("crc_r10w10_clmp", f"{100*crc['head11_rho10_w10']['cluster_max']['tier_b']['clamped_frac']:.1f}"),
        ("dunn_h11_sens", f"{100*dunn['head11_crc_rho10_w10']['sens_mean']:.2f}"),
        ("dunn_h11_spec", f"{100*dunn['head11_crc_rho10_w10']['spec_mean']:.2f}"),
        ("dunn_h11_mel", f"{100*dunn['head11_crc_rho10_w10']['mel_sens_mean']:.2f}"),
    ])
    suppl.extend([
        ("st2b_dunn_bin_sens", f"{100*dunn['binary_base']['sens_mean']:.2f}"),
        ("st2b_dunn_bin_spec", f"{100*dunn['binary_base']['spec_mean']:.2f}"),
        ("st2b_dunn_h11_tbmel", f"{100*dunn['head11_crc_rho10_w10']['tb_mel_sens_mean']:.2f}"),
    ])

    # Unified 100% Head-11 Pillar 2
    p2h = ff["pillar2_head11_unified"]
    lscp = p2h["lscp_head11_recalibrated"]["targets"]
    dr_t = p2h["aci_and_stratified_dr_head11"]["targets"]
    t2b = p2h["table2b_head11"]["rows"]
    lowdim = p2h["suppl_table4a_lowdim_head11"]
    main.extend([
        ("p2_t2b_ta_abst", f"{100*t2b['TIER_A_IID_CTRL']['wcp_label_free']['abstention_rate']:.2f}"),
        ("p2_lscp_ddi_recal", f"{100*lscp['DDI']['modality_recalibrated']['sens']:.2f}"),
        ("p2_lscp_ddi2_recal", f"{100*lscp['DDI2']['modality_recalibrated']['sens']:.2f}"),
        ("p2_lscp_f4_recal", f"{100*lscp['FST_IV_VI']['modality_recalibrated']['sens']:.2f}"),
        ("p2_lscp_ddi2_brier", f"{lscp['DDI2']['brier_mlls']:.4f}"),
        ("p2_dr_pool_sens", f"{100*dr_t['TIER_B_POOLED']['guarded_dr_stratified_10pct']['sensitivity_mean']:.2f}"),
        ("p2_dr_mra_sens", f"{100*dr_t['MRA_MIDAS']['guarded_dr_stratified_10pct']['sensitivity_mean']:.2f}"),
        ("p2_dr_ddi_sens", f"{100*dr_t['DDI']['guarded_dr_stratified_10pct']['sensitivity_mean']:.2f}"),
        ("p2_dr_ddi2_sens", f"{100*dr_t['DDI2']['guarded_dr_stratified_10pct']['sensitivity_mean']:.2f}"),
        ("p2_dr_f4_frz", f"{100*dr_t['FST_IV_VI']['guarded_dr_stratified_10pct']['q1_freeze_frac_mean']:.1f}"),
        ("p2_dr_f4_spec", f"{100*dr_t['FST_IV_VI']['guarded_dr_stratified_10pct']['effective_specificity_mean']:.2f}"),
    ])
    tex_only.extend([
        ("t2b_derm7pt_abst", f"{100*t2b['MILK10K_TO_DERM7PT']['wcp_label_free']['abstention_rate']:.2f}"),
    ])
    suppl.extend([
        ("st4a_pca_mra_sens", f"{100*lowdim['pca16_mod']['MRA_MIDAS']['sens']:.2f}"),
        ("st4a_pca_mra_spec", f"{100*lowdim['pca16_mod']['MRA_MIDAS']['spec']:.2f}"),
        ("st4a_pca_pool_spec", f"{100*lowdim['pca16_mod']['TIER_B_POOLED']['spec']:.2f}"),
        ("st4a_pca_ddi2_spec", f"{100*lowdim['pca16_mod']['DDI2']['spec']:.2f}"),
        ("st4a_3log_mra_sens", f"{100*lowdim['h11_3logits_mod']['MRA_MIDAS']['sens']:.2f}"),
    ])

    # VLM-500 clean (zero Gemini, zero post-2025, strict per-archive abstention zone)
    zs2d = p2["zeroshot_encoders_2d"]
    c2a = p2["construct_alignment_2a"]
    dv2b = p2["dual_view_139_2b"]
    lora_fm = p2["medgemma4b_res_mod_parity_2b"]["conditions"]["lora_mg4_448_fixedmod"]
    enc = p2["encoder_baselines_vlm500"]
    ab = ff["vlm500_clean"]["abstention_per_archive_mondrian"]

    main.extend([
        ("vlm_zs_dlp_ovr", f"{zs2d['dermlip_panderm_zeroshot']['native']['overall']['auroc']:.4f}"),
        ("vlm_zs_dlp_f4", f"{zs2d['dermlip_panderm_zeroshot']['native']['fst_iv_vi']['auroc']:.4f}"),
        ("vlm_q3_p2", f"{c2a['qwen2_5_vl_3b_instruct']['prompts']['P2_mal_concise']['native']['overall']['auroc']:.4f}"),
        ("vlm_q3_p4", f"{c2a['qwen2_5_vl_3b_instruct']['prompts']['P4_mal_abcde']['native']['overall']['auroc']:.4f}"),
        ("vlm_mg27_p2", f"{c2a['medgemma_27b_it']['prompts']['P2_mal_concise']['native']['overall']['auroc']:.4f}"),
        ("vlm_ll11_p1", f"{c2a['llama_3_2_11b_vision']['prompts']['P1_mal_aligned']['native']['overall']['auroc']:.4f}"),
        ("vlm_lora_fm_ovr", f"{lora_fm['native']['overall']['auroc']:.4f}"),
        ("vlm_lora_fm_tb", f"{lora_fm['native']['tier_b']['auroc']:.4f}"),
        ("vlm_lora_fm_f4", f"{lora_fm['native']['fst_iv_vi']['auroc']:.4f}"),
        ("vlm_h11_ovr", f"{enc['head11_rho1']['native']['overall']['auroc']:.4f}"),
        ("vlm_dv_q32", f"{dv2b['qwen2_5_vl_32b']['P1_mal_aligned']['dual_auroc']:.4f}"),
        ("vlm_dv_mg27", f"{dv2b['medgemma_27b_it']['P1_mal_aligned']['dual_auroc']:.4f}"),
        ("vlm_abst_n", f"{ab['n_abst']}"),
        ("vlm_abst_enc", f"{ab['encoder_auroc']:.4f}"),
        ("vlm_abst_q3p4", f"{ab['adjudicators']['zs_qwen3b_P4']['auroc']:.4f}"),
        ("vlm_abst_q3p4_bl", f"{ab['adjudicators']['zs_qwen3b_P4']['rank_blend_auroc']:.4f}"),
        ("vlm_abst_dlp", f"{ab['adjudicators']['zs_dermlip_panderm']['auroc']:.4f}"),
    ])
    for ak, ad in ab["adjudicators"].items():
        suppl.append((f"st3c_{ak}_auc", f"{ad['auroc']:.4f}"))

    return main, suppl, tex_only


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

    main_checks, suppl_checks, tex_only_checks = _build_expected_checks(stats)
    missing_md = [(lbl, val) for lbl, val in main_checks if val not in md_text]
    tex_norm = tex_text.replace(r"\%", "%").replace("$-", "−").replace("$+", "+")
    missing_tex = [
        (lbl, val)
        for lbl, val in (main_checks + tex_only_checks)
        if val not in tex_norm and val.replace("−", "-") not in tex_norm
    ]
    suppl_norm = suppl_tex.replace(r"\%", "%").replace("$-", "−").replace("$+", "+")
    missing_suppl = [
        (lbl, val)
        for lbl, val in suppl_checks
        if val not in suppl_norm and val.replace("−", "-") not in suppl_norm
    ]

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
    if "anti-conservative" not in suppl_tex:
        struct_fails.append("Supplementary Note 1 missing corrected anti-conservative multi-stratum bound")
    if "21.2\\%" not in suppl_tex:
        struct_fails.append("Supplementary Note 1 missing pi_mel=0.03 bound (21.2%)")

    # Ensure zero retired sections / falsehoods
    for bad in ("Nested-120", "Gemini 3.5", "post-cutoff 2025", "detached auxiliary heads", "proving biopsy-trained conformal"):
        if bad.lower() in tex_text.lower() or bad.lower() in suppl_tex.lower():
            struct_fails.append(f"Retired/forbidden phrase present: {bad}")

    # Verify Extended Data Table 1 FST column sums
    ed_rows = re.findall(r"&\s*(\d[\d,]*)\s*&\s*(\d[\d,]*)\s*&\s*(\d[\d,]*)(?:\$\^\{c\}\$)?\s*\\\\", tex_text)
    if len(ed_rows) >= 7:
        c1 = sum(int(r[0].replace(",", "")) for r in ed_rows[:7])
        c2 = sum(int(r[1].replace(",", "")) for r in ed_rows[:7])
        c3 = sum(int(r[2].replace(",", "")) for r in ed_rows[:7])
        if (c1, c2, c3) != (2779, 495, 8051):
            struct_fails.append(f"Extended Data Table 1 FST sums mismatch: {(c1, c2, c3)}")

    # Check raw markdown leaks (** or backticks) inside LaTeX files
    for fname, txt in [("manuscript.tex", tex_text), ("supplementary.tex", suppl_tex)]:
        for idx, line in enumerate(txt.splitlines(), start=1):
            if line.strip().startswith("%"):
                continue
            if "**" in line:
                struct_fails.append(f"{fname}:{idx} raw '**'")
            if re.search(r"(?<!`)`[^`]+`(?!`)", line):
                struct_fails.append(f"{fname}:{idx} raw backtick")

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
        "q_proj", "malignancy_prob_pct", "clinical_only",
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
            "0.8829", "0.8671", "0.8624", "0.1572", "0.6535", "0.8294", "0.5010", "0.6918",
            "0.4300", "0.7402", "0.8173", "0.6862", "0.6888", "0.7813", "0.8443", "0.8413",
            "16 / 542", "84.97", "15.96", "3.58", "94.80", "97.83", "62.50", "98.77", "94.47",
            "16.11", "92.51", "25.73", "10.29", "2.78", "96.14", "95.88", "96.73", "94.78",
            "73.3", "3.99", "0.7729", "0.7581", "0.8322", "0.6995", "0.8603", "0.7069", "0.7327",
            "0.6810", "243", "10,160", "908", "Patient and public involvement", "Funding.", "Extended Data Table 1",
        ]:
            if tok not in pdf_txt:
                pdf_missing_tokens.append(tok)
        s_reader = pypdf.PdfReader(str(suppl_pdf_path))
        s_txt = "\n".join((p.extract_text() or "") for p in s_reader.pages)
        for stok in [
            "Proposition 1", "anti-conservative", "21.2%", "95.54", "33.60", "32.53", "64.26",
            "20.56", "31.20", "3.98", "98.77", "94.47", "0.8413", "0.7115", "0.7069", "0.7327",
            "97.00", "33.06", "94.22", "0.8173", "0.6862", "0.7813", "0.7711", "0.8322",
            "27 Individual Items", "30 Individual Items", "19 Individual Items",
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

    total_checks = len(main_checks) + len(suppl_checks) + len(tex_only_checks)
    lines = [
        "# Manuscript Consistency Audit Report (Final Feature Freeze)",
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
        f"- **Checks evaluated (Main + Supplement + TeX CIs):** {total_checks} ({len(main_checks)} main + {len(suppl_checks)} suppl + {len(tex_only_checks)} tex)",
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
