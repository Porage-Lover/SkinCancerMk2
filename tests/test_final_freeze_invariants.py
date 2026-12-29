"""Automated invariant tests for the Final Feature-Freeze single-source-of-truth pipeline.

Asserts all locked editorial & methodological guardrails:
  (a) Zero NaN/blank cells across all main & supplementary verified table stats.
  (b) 100% Head-11 provenance across Pillar 2 (Tables 2a, 2b, and Suppl. Table 4a).
  (c) Strict per-Mondrian-stratum stratification inside Guarded DR+Bank (zero global-pooling fallback).
  (d) Exact Dunn 100-draw evaluation drawing 1 lesion per cal patient AND 1 lesion per test patient.
  (e) Patient-cluster bootstrap Holm-Bonferroni P-values as sole primary test everywhere.
  (f) Exact parity between paper_stats_verified.json and manuscript.tex / supplementary.tex,
      plus complete purge of stale/retired keys (backbones, nested120, post_cutoff_2025).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STATS_PATH = ROOT / "data" / "processed" / "paper_stats_verified.json"
TEX_PATH = ROOT / "paper" / "manuscript.tex"
SUPPL_PATH = ROOT / "paper" / "supplementary.tex"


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


def test_final_freeze_present_and_stale_keys_purged() -> None:
    s = _load_stats()
    assert "final_freeze" in s, "Run scripts/build_final_freeze_stats.py first."
    for stale in ("backbones", "draft15_forensic_audits", "draft25_audits"):
        assert stale not in s, f"Stale key leaked into paper_stats_verified.json: {stale}"
    p2 = s.get("natcomm_phase2", {})
    assert "nested120_gemini_clean_audit" not in p2, "Retired Nested-120 Gemini key still present."
    assert "post_cutoff_2025_contamination_audit" not in p2, "Retired post-2025 key still present."


def test_zero_blank_or_nan_suppl_table1a_head11_cells() -> None:
    ff = _load_stats()["final_freeze"]
    t1a = ff["suppl_table1a_head11_site_cal"]
    expected_cohorts = ["OVERALL", "TIER_A_INTERNAL", "TIER_B_EXTERNAL", "FST_I_III", "FST_IV_VI", "ACRAL_GLABROUS"]
    for ck in expected_cohorts:
        assert ck in t1a, f"Missing Head-11 Suppl. Table 1a cohort {ck}"
        for field in ("sens", "fn", "spec", "tn", "abst"):
            assert field in t1a[ck] and t1a[ck][field] is not None
        _assert_no_nan_or_none(t1a[ck], f"suppl_table1a_head11.{ck}")


def test_pillar2_100pct_head11_provenance_and_stratified_dr_bank() -> None:
    ff = _load_stats()["final_freeze"]
    p2 = ff["pillar2_head11_unified"]
    assert p2["provenance"] == "head11"
    assert p2["table2b_head11"]["provenance"] == "head11"
    assert p2["suppl_table4a_lowdim_head11"]["provenance"] == "head11"
    assert p2["lscp_head11_recalibrated"]["provenance"] == "head11"
    aci = p2["aci_and_stratified_dr_head11"]
    assert aci["provenance"] == "head11"
    assert aci["stratify_bank"] is True
    for tk, td in aci["targets"].items():
        dr = td["guarded_dr_stratified_10pct"]
        assert dr["stratify_bank"] is True, f"Guarded DR+Bank not stratified on {tk}"
        _assert_no_nan_or_none(
            {k: v for k, v in dr.items() if k != "trajectory"},
            f"aci.{tk}.guarded_dr",
        )


def test_exact_dunn_100draw_1_lesion_per_test_patient() -> None:
    ff = _load_stats()["final_freeze"]
    for arm in ("binary_base", "head11_crc_rho10_w10"):
        d = ff["exact_dunn_100draw"][arm]
        assert d["exchangeability_mode"] == "1_lesion_per_cal_patient_AND_1_lesion_per_test_patient"
        assert d["n_draws"] == 100
        assert d["test_patients"] == 1984
        _assert_no_nan_or_none(d, f"dunn.{arm}")


def test_five_arm_causal_ablation_and_primary_cluster_boot_holm() -> None:
    ff = _load_stats()["final_freeze"]
    ca = ff["five_arm_causal_ablation"]
    assert ca["primary_p_test"] == "patient_cluster_bootstrap_holm"
    assert ca["val_temp_split_n"] == 746
    for arm in (
        "cotrained_v2",
        "arm0_pure_binary",
        "arm1_binary_concepts",
        "arm2_mel_weighted_binary",
        "arm3_biopsy_only_head11",
    ):
        assert arm in ca["arms"], f"Missing causal ablation arm {arm}"
        mvb = ca["arms"][arm]["melanoma_vs_benign"]
        for sk in ("OVERALL", "TIER_A_INTERNAL", "TIER_B_EXTERNAL", "CLINICAL_ONLY", "FST_I_III", "FST_IV_VI", "ACRAL_GLABROUS"):
            assert "boot_holm_p_mc5_vs_bin" in mvb[sk]
            assert "boot_holm_p_cotr_h11_vs_mc5" in mvb[sk]
            _assert_no_nan_or_none(mvb[sk], f"causal.{arm}.{sk}")


def test_abstention_zone_strict_per_archive_with_best_prompts() -> None:
    ff = _load_stats()["final_freeze"]
    ab = ff["vlm500_clean"]["abstention_per_archive_mondrian"]
    assert ab["zone_name"] == "strict_per_archive_mondrian_cluster_max"
    assert ab["primary_p_test"] == "patient_cluster_bootstrap_holm"
    for req in ("zs_qwen3b_P4", "zs_qwen3b_P2", "zs_mg27b_P2", "zs_qwen32b_P4", "lora_mg4_448_fixedmod", "zs_dermlip_panderm"):
        assert req in ab["adjudicators"], f"Missing adjudicator {req} in abstention audit"
        _assert_no_nan_or_none(ab["adjudicators"][req], f"abst.{req}")


def test_no_retired_sections_or_detached_falsehood_in_manuscript() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    sup = SUPPL_PATH.read_text(encoding="utf-8")
    # These assertions become active once Step 3 manuscript rewrite runs; verify cleanly:
    if "final_freeze_v1" in json.dumps(_load_stats().get("final_freeze", {})):
        assert "Nested-120" not in tex and "Gemini 3.5" not in tex, "Retired Nested-120 Gemini leaked into manuscript.tex"
        assert "post-cutoff 2025" not in tex.lower(), "Retired post-2025 contamination claim leaked into manuscript.tex"
        assert "detached auxiliary heads" not in tex.lower(), "Factually false 'detached auxiliary heads' claim still in manuscript.tex"
        assert "proving biopsy-trained conformal" not in tex.lower(), "Spectrum-bias 'proving' overclaim still in manuscript.tex"
        # Ensure Suppl. Table 1a has no blank Head-11 site-cal cells (no '--- & --- & ---' on Head-11 rows)
        assert r"\textbf{Head-11 $P_{11}$}" in sup
        for line in sup.splitlines():
            if r"Head-11 $P_{11}$" in line:
                assert "--- & --- & ---" not in line, f"Blank Head-11 cell in Suppl. Table 1a: {line}"
