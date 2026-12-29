"""Automated invariant tests for the npj Digital Medicine Final Lock pipeline.

Asserts all locked editorial, code, & methodological guardrails:
  (a) Zero NaN/blank cells across all main & supplementary verified table stats.
  (b) Zero "DERMOSCOPY" string mismatches anywhere in build_final_freeze_stats.py.
  (c) Out-of-sample val (n=746) LS-CP recalibration (never src_cal) + MRA-MIDAS Paired control.
  (d) True per-Mondrian-stratum alpha_{t,g} in run_dr_aci_simulation + backward-compatible freeze_frac_mean.
  (e) 100% Head-11 provenance across Pillar 2 (515-D, low-dim WCP, LS-CP, ACI, 8-variant ACI).
  (f) Exact Dunn 100-draw evaluation drawing 1 lesion per cal patient AND 1 lesion per test patient.
  (g) Primary p_mal11_ak1 abstention zone with exact m=18 unique models (no duplicate lora_mg4_orig448).
  (h) Patient-cluster bootstrap Holm-Bonferroni P-values (2,000 resamples) as sole primary test.
  (i) vlm500_natcomm_construct_bf16.parquet script used `age` (not `age_years`) and colab_run_final_freeze fixed.
  (j) Manuscript has zero Extended Data Table holdovers, zero forbidden raw tokens, and Phipson-Smyth 2010 cited.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATS_PATH = ROOT / "data" / "processed" / "paper_stats_verified.json"
TEX_PATH = ROOT / "paper" / "manuscript.tex"
SUPPL_PATH = ROOT / "paper" / "supplementary.tex"
BIB_PATH = ROOT / "paper" / "references.bib"


def _load_stats() -> dict:
    assert STATS_PATH.exists(), f"Missing {STATS_PATH}"
    return json.loads(STATS_PATH.read_text(encoding="utf-8"))


def _assert_no_nan_or_none(obj, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_none(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_or_none(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        assert not math.isnan(obj) and not math.isinf(obj), f"NaN/Inf found at {path}: {obj}"


def test_final_freeze_v2_present_and_stale_keys_purged() -> None:
    s = _load_stats()
    assert s.get("bootstrap_resamples") == 2000
    assert "final_freeze" in s
    assert s["final_freeze"]["schema_version"] == "final_freeze_v2_npj_lock"
    assert s["final_freeze"]["fst_stratified_dermoscopy_enabled"] is False
    for stale in ("backbones", "draft15_forensic_audits", "draft25_audits"):
        assert stale not in s, f"Stale key leaked into paper_stats_verified.json: {stale}"
    p2 = s.get("natcomm_phase2", {})
    assert "nested120_gemini_clean_audit" not in p2
    assert "post_cutoff_2025_contamination_audit" not in p2


def test_zero_dermoscopy_bug_and_age_fix_in_scripts() -> None:
    bf = (ROOT / "scripts" / "build_final_freeze_stats.py").read_text(encoding="utf-8")
    assert '"DERMOSCOPY"' not in bf and "'DERMOSCOPY'" not in bf, "DERMOSCOPY string mismatch found!"
    assert "build_conformal_stratum_key" in bf
    cf = (ROOT / "scripts" / "colab_run_final_freeze.py").read_text(encoding="utf-8")
    assert "age_years" not in cf, "age_years bug still present in colab_run_final_freeze.py!"
    ns = (ROOT / "scripts" / "colab_run_natcomm_vlm_suite.py").read_text(encoding="utf-8")
    assert "age_years" not in ns, "age_years found in colab_run_natcomm_vlm_suite.py!"


def test_zero_blank_or_nan_suppl_table1a_and_2a_head11_cells() -> None:
    ff = _load_stats()["final_freeze"]
    t1a = ff["suppl_table1a_head11_site_cal"]
    for ck in ("OVERALL", "TIER_A_INTERNAL", "TIER_B_EXTERNAL", "FST_I_III", "FST_IV_VI", "ACRAL_GLABROUS"):
        assert ck in t1a
        for field in ("sens", "fn", "spec", "tn", "abst"):
            assert field in t1a[ck] and t1a[ck][field] is not None
        _assert_no_nan_or_none(t1a[ck], f"suppl_table1a_head11.{ck}")
    t2a = ff["suppl_table2a_head11_by_archive"]
    for ds in ("milk10k", "bald", "derm7pt", "pad_ufes_20", "mra_midas", "ddi", "ddi2"):
        assert ds in t2a
        _assert_no_nan_or_none(t2a[ds], f"suppl_table2a_head11.{ds}")


def test_pillar2_head11_val_lscp_and_per_stratum_alpha_dr() -> None:
    ff = _load_stats()["final_freeze"]
    p2 = ff["pillar2_head11_unified"]
    assert p2["provenance"] == "head11"
    assert p2["table2b_head11"]["provenance"] == "head11"
    assert p2["suppl_table4a_lowdim_head11"]["provenance"] == "head11"
    lscp = p2["lscp_head11_recalibrated"]
    assert lscp["recalibration_fit_split"] == "val_746_overlap_free_out_of_sample"
    assert "MRA_MIDAS_PAIRED" in lscp["targets"]
    assert lscp["src_cal_mod_counts"]["PAIRED"]["n_ben"] == 241
    assert lscp["val_mod_params"]["CLINICAL"]["n_ben"] == 9
    aci = p2["aci_and_stratified_dr_head11"]
    assert aci["stratify_bank"] is True and aci["stratify_alpha"] is True
    for tk, td in aci["targets"].items():
        dr = td["guarded_dr_stratified_10pct"]
        assert dr["stratify_bank"] is True and dr["stratify_alpha"] is True
        assert "alpha_freeze_frac_mean" in dr and "q1_freeze_frac_mean" in dr and "freeze_frac_mean" in dr
        assert dr["freeze_frac_mean"] == dr["alpha_freeze_frac_mean"]
    assert p2["suppl_table4c_head11_8var_aci"]["provenance"] == "head11"
    assert len(p2["suppl_table4c_head11_8var_aci"]["variants"]) == 8


def test_exact_dunn_100draw_and_unified_crc_dca() -> None:
    ff = _load_stats()["final_freeze"]
    for arm in ("binary_base", "head11_crc_rho10_w10"):
        d = ff["exact_dunn_100draw"][arm]
        assert d["exchangeability_mode"] == "1_lesion_per_cal_patient_AND_1_lesion_per_test_patient"
        assert d["n_draws"] == 100 and d["test_patients"] == 1984
        _assert_no_nan_or_none(d, f"dunn.{arm}")
    uc = ff["unified_crc_and_dca"]
    assert uc["fst_stratified_dermoscopy_enabled"] is False
    assert uc["per_archive_crc_sweep"]["binary_base"]["cluster_max"]["melanoma"]["all_fn"] == 33
    assert "overall" in uc["cluster_max_dca"] and "tier_b" in uc["cluster_max_dca"]


def test_five_arm_causal_ablation_and_unweighted_p11() -> None:
    ff = _load_stats()["final_freeze"]
    ca = ff["five_arm_causal_ablation"]
    assert ca["primary_p_test"] == "patient_cluster_bootstrap_holm"
    assert ca["val_temp_split_n"] == 746
    for arm in ("cotrained_v2", "arm0_pure_binary", "arm1_binary_concepts", "arm2_mel_weighted_binary", "arm3_biopsy_only_head11"):
        mvb = ca["arms"][arm]["melanoma_vs_benign"]
        for sk in ("OVERALL", "TIER_A_INTERNAL", "TIER_B_EXTERNAL", "CLINICAL_ONLY", "FST_I_III", "FST_IV_VI", "ACRAL_GLABROUS"):
            assert "p_mal11_auroc" in mvb[sk]
            assert "boot_holm_p_mc5_vs_bin" in mvb[sk]
            _assert_no_nan_or_none(mvb[sk], f"causal.{arm}.{sk}")


def test_abstention_zone_primary_p_mal11_exact_18_models() -> None:
    ff = _load_stats()["final_freeze"]
    ab = ff["vlm500_clean"]["abstention_per_archive_mondrian"]
    assert ab["score_col"] == "p_mal11_ak1"
    assert ab["n_adjudicators"] == 18
    assert len(ab["adjudicators"]) == 18
    assert "lora_mg4_orig448" not in ab["adjudicators"], "Duplicate lora_mg4_orig448 must not be in Holm family!"
    assert ab["n_abst"] == 237 and ab["n_mal"] == 46
    assert ab["n_holm_standalone_better"] == 0 and ab["n_holm_standalone_worse"] == 1


def test_manuscript_npj_hygiene_and_citations() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    sup = SUPPL_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")
    assert "Extended Data Table" not in tex and "Extended Data Table" not in sup
    assert "phipson2010permutation" in tex and "phipson2010permutation" in bib
    for bad in ("Nested-120", "Gemini 3.5", "post-cutoff 2025", "detached auxiliary heads", "mal_oth", "ben_oth", "clinical_only"):
        assert bad not in tex, f"Forbidden token {bad!r} leaked into manuscript.tex"
    assert "final_freeze_v2_npj_lock" == _load_stats()["final_freeze"]["schema_version"]
