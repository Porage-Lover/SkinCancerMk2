from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from backend.core.schemas import (
    AnatomicalDomain,
    BackboneId,
    FSTStratum,
    Modality,
    RetrievalSupportStatus,
    TriageAction,
)
from backend.services.conformal_referral import (
    MondrianConformalCalibrator,
    _finite_sample_quantile,
)
from backend.services.phenotype_retrieval import (
    PhenotypeRetriever,
    build_evidence_bank_from_arrays,
)


def test_mondrian_conformal_empirical_fn_coverage_without_majority_shrinkage(tmp_path: Path):
    rng = np.random.default_rng(42)

    # Majority easy stratum: PAIRED|NON_ACRAL_CUTANEOUS
    n_maj_cal = 200
    maj_y = np.array([1] * 80 + [0] * 120)
    maj_p = np.where(
        maj_y == 1,
        rng.beta(9.0, 1.0, size=n_maj_cal),
        rng.beta(1.0, 9.0, size=n_maj_cal),
    )

    # Minority harder stratum: CLINICAL|FST_IV_VI_NON_ACRAL (lower separation, n_cal_mal = 60)
    n_min_cal = 120
    min_y = np.array([1] * 60 + [0] * 60)
    min_p = np.where(
        min_y == 1,
        np.clip(rng.normal(0.65, 0.16, size=n_min_cal), 0.02, 0.99),
        np.clip(rng.normal(0.32, 0.15, size=n_min_cal), 0.01, 0.98),
    )

    cal = MondrianConformalCalibrator(
        alpha_fn=0.05, alpha_fp=0.15, fst_stratified_dermoscopy_enabled=False
    )
    cal.fit(
        p_mal=np.concatenate([maj_p, min_p]),
        y_mal=np.concatenate([maj_y, min_y]),
        modalities=[Modality.PAIRED] * n_maj_cal + [Modality.CLINICAL] * n_min_cal,
        anatomical_domains=[AnatomicalDomain.NON_ACRAL_CUTANEOUS] * (n_maj_cal + n_min_cal),
        fst_strata=[FSTStratum.UNKNOWN_FST] * n_maj_cal + [FSTStratum.FST_IV_VI] * n_min_cal,
    )

    maj_bucket = cal.quantiles["PAIRED|NON_ACRAL_CUTANEOUS"]
    min_bucket = cal.quantiles["CLINICAL|FST_IV_VI_NON_ACRAL"]
    # PAIRED and DERMOSCOPIC never pooled
    assert "PAIRED|NON_ACRAL_CUTANEOUS" in cal.quantiles
    assert "DERMOSCOPIC|NON_ACRAL_CUTANEOUS" not in cal.quantiles
    # Minority quantile is strictly larger (wider safety margin) — never shrunk toward majority
    assert min_bucket["q_hat_malignant"] > maj_bucket["q_hat_malignant"]

    # Held-out test evaluation on harder minority stratum (n_test_mal = 400)
    test_min_p = np.clip(rng.normal(0.65, 0.16, size=400), 0.02, 0.99)
    fn_errors = 0
    for p_val in test_min_p:
        res = cal.predict(
            p_mal=float(p_val),
            modality=Modality.CLINICAL,
            anatomical_domain=AnatomicalDomain.NON_ACRAL_CUTANEOUS,
            fst_stratum=FSTStratum.FST_IV_VI,
        )
        if "malignant" not in res.prediction_set:
            fn_errors += 1

    fn_rate = fn_errors / 400.0
    assert fn_rate <= 0.05 + 0.04

    # Save & reload JSON round-trip
    q_path = tmp_path / "conformal_quantiles.json"
    cal.save_json(q_path)
    reloaded = MondrianConformalCalibrator.load_json(q_path)
    res_a = cal.predict(0.55, Modality.CLINICAL, AnatomicalDomain.NON_ACRAL_CUTANEOUS, FSTStratum.FST_IV_VI)
    res_b = reloaded.predict(0.55, Modality.CLINICAL, AnatomicalDomain.NON_ACRAL_CUTANEOUS, FSTStratum.FST_IV_VI)
    assert res_a == res_b


def test_small_sample_strata_clamp_safely_to_one_and_cv_plus():
    # Empty array -> 1.0, clamped=True
    q_empty, clamped_empty = _finite_sample_quantile(np.array([], dtype=np.float64), alpha=0.05)
    assert q_empty == 1.0 and clamped_empty is True

    # n=5 at alpha=0.05: ceil(6 * 0.95) / 5 = 6/5 > 1.0 -> clamps to 1.0 without ValueError
    q_small, clamped_small = _finite_sample_quantile(
        np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64), alpha=0.05
    )
    assert q_small == 1.0 and clamped_small is True

    # Small stratum in calibrator forces safe abstention (both labels included)
    cal = MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15)
    cal.fit(
        p_mal=np.array([0.8, 0.7, 0.6, 0.2, 0.1]),
        y_mal=np.array([1, 1, 1, 0, 0]),
        modalities=[Modality.DERMOSCOPIC] * 5,
        anatomical_domains=[AnatomicalDomain.ACRAL_GLABROUS] * 5,
        fst_strata=[FSTStratum.UNKNOWN_FST] * 5,
    )
    res_small = cal.predict(
        p_mal=0.92,
        modality=Modality.DERMOSCOPIC,
        anatomical_domain=AnatomicalDomain.ACRAL_GLABROUS,
        fst_stratum=FSTStratum.UNKNOWN_FST,
    )
    assert res_small.small_sample_clamped is True
    assert res_small.triage_action == TriageAction.CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL

    # Exact Vovk order statistic S_(k): for n=22 and alpha=0.10, k=ceil(23*0.9)=21 -> S_(21)=0.21 (not 0.22)
    q_unit, clamped_unit = _finite_sample_quantile(np.linspace(0.01, 0.22, 22), alpha=0.10)
    assert clamped_unit is False
    assert q_unit == pytest.approx(0.21, abs=1e-6)

    # 5-fold CV+ on n=30 minority stratum
    rng = np.random.default_rng(7)
    y_cv = np.array([1] * 22 + [0] * 18)
    p_cv = np.where(y_cv == 1, rng.uniform(0.6, 0.98, size=40), rng.uniform(0.05, 0.4, size=40))
    pids = [f"PAT_{i // 2}" for i in range(40)]
    cv_summary = cal.fit_cross_conformal_cv_plus(
        p_mal=p_cv,
        y_mal=y_cv,
        patient_uids=pids,
        modalities=[Modality.CLINICAL] * 40,
        anatomical_domains=[AnatomicalDomain.NON_ACRAL_CUTANEOUS] * 40,
        fst_strata=[FSTStratum.FST_IV_VI] * 40,
        n_splits=5,
    )
    assert "CLINICAL|FST_IV_VI_NON_ACRAL" in cv_summary
    assert cv_summary["CLINICAL|FST_IV_VI_NON_ACRAL"]["n_cal_malignant"] == 22


def test_whitened_faiss_retrieval_macos_coexistence_fst_transparency_and_padding_strip(
    tmp_path: Path,
):
    # Coexistence with PyTorch ops on macOS
    t = torch.randn(4, 32)
    _ = torch.linalg.norm(t, dim=-1)

    rng = np.random.default_rng(99)
    dim = 8

    # 8 DERMOSCOPIC NON_ACRAL (no FST labels -> fst_clinician=None)
    # 5 CLINICAL NON_ACRAL FST IV-VI (fst=5)
    # 5 CLINICAL NON_ACRAL FST I-III (fst=2)
    # 2 DERMOSCOPIC ACRAL_GLABROUS (< 3 neighbors -> tests idx==-1 stripping!)
    n_train = 20
    z_train = rng.normal(scale=0.25, size=(n_train, dim)).astype(np.float32)
    # Make cluster directions cohesive per group
    z_train[:8, 0] += 4.0
    z_train[8:13, 1] += 4.0
    z_train[13:18, 2] += 4.0
    z_train[18:20, 3] += 4.0
    z_train /= np.linalg.norm(z_train, axis=1, keepdims=True)

    meta_rows = []
    for i in range(8):
        meta_rows.append(
            {
                "lesion_uid": f"derm_{i}",
                "source_dataset": "milk10k",
                "modality": Modality.DERMOSCOPIC.value,
                "anatomical_domain": AnatomicalDomain.NON_ACRAL_CUTANEOUS.value,
                "fst_clinician": None,
                "dx_label": "mel" if i % 2 == 0 else "nv",
                "biopsy_proven": True,
            }
        )
    for i in range(5):
        meta_rows.append(
            {
                "lesion_uid": f"clin_dark_{i}",
                "source_dataset": "pad_ufes_20",
                "modality": Modality.CLINICAL.value,
                "anatomical_domain": AnatomicalDomain.NON_ACRAL_CUTANEOUS.value,
                "fst_clinician": 5,
                "dx_label": "bcc",
                "biopsy_proven": True,
            }
        )
    for i in range(5):
        meta_rows.append(
            {
                "lesion_uid": f"clin_light_{i}",
                "source_dataset": "pad_ufes_20",
                "modality": Modality.CLINICAL.value,
                "anatomical_domain": AnatomicalDomain.NON_ACRAL_CUTANEOUS.value,
                "fst_clinician": 2,
                "dx_label": "akiec",
                "biopsy_proven": True,
            }
        )
    for i in range(2):
        meta_rows.append(
            {
                "lesion_uid": f"acral_{i}",
                "source_dataset": "bald",
                "modality": Modality.DERMOSCOPIC.value,
                "anatomical_domain": AnatomicalDomain.ACRAL_GLABROUS.value,
                "fst_clinician": None,
                "dx_label": "mel",
                "biopsy_proven": True,
            }
        )

    cal_vecs = z_train[:13] + rng.normal(scale=0.05, size=(13, dim)).astype(np.float32)
    cal_vecs /= np.linalg.norm(cal_vecs, axis=1, keepdims=True)
    cal_meta = meta_rows[:13]

    bank_dir = tmp_path / "evidence_bank"
    cutoffs_path = tmp_path / "processed" / "retrieval_cutoffs.json"
    build_evidence_bank_from_arrays(
        backbone_id=BackboneId.DERMFM_ZERO,
        train_vectors=z_train,
        train_metadata=meta_rows,
        cal_vectors=cal_vecs,
        cal_metadata=cal_meta,
        bank_dir=bank_dir,
        cutoffs_path=cutoffs_path,
        whitening_dim=dim,
    )

    retriever = PhenotypeRetriever(
        bank_dir=bank_dir, cutoffs_path=cutoffs_path, min_stratum_malignant=0
    )

    # 1. DERMOSCOPIC query with FST_I_III supplied, but derm bank lacks clinician FST -> fst_filter_applied=False
    res_derm = retriever.query(
        backbone_id=BackboneId.DERMFM_ZERO,
        z_joint=z_train[0],
        modality=Modality.DERMOSCOPIC,
        anatomical_domain=AnatomicalDomain.NON_ACRAL_CUTANEOUS,
        fst_stratum=FSTStratum.FST_I_III,
    )
    assert res_derm.fst_filter_applied is False
    assert res_derm.support_status == RetrievalSupportStatus.SUPPORTED
    assert len(res_derm.neighbors) == 3

    # 2. CLINICAL query with FST_IV_VI -> bank HAS clinician FST -> filters strictly to FST IV-VI (fst_filter_applied=True)
    res_clin = retriever.query(
        backbone_id=BackboneId.DERMFM_ZERO,
        z_joint=z_train[8],
        modality=Modality.CLINICAL,
        anatomical_domain=AnatomicalDomain.NON_ACRAL_CUTANEOUS,
        fst_stratum=FSTStratum.FST_IV_VI,
    )
    assert res_clin.fst_filter_applied is True
    assert res_clin.support_status == RetrievalSupportStatus.SUPPORTED
    assert len(res_clin.neighbors) == 3
    assert all(n.fst_clinician in {4, 5, 6} for n in res_clin.neighbors)

    # 2b. Default production min_stratum_malignant=20 safety guard quarantines under-supported stratum (5 < 20)
    prod_retriever = PhenotypeRetriever(bank_dir=bank_dir, cutoffs_path=cutoffs_path)
    res_quarantined = prod_retriever.query(
        backbone_id=BackboneId.DERMFM_ZERO,
        z_joint=z_train[8],
        modality=Modality.CLINICAL,
        anatomical_domain=AnatomicalDomain.NON_ACRAL_CUTANEOUS,
        fst_stratum=FSTStratum.FST_IV_VI,
    )
    assert res_quarantined.support_status == RetrievalSupportStatus.INSUFFICIENT_MATCHING_REFERENCE
    assert res_quarantined.neighbors == []

    # 3. Stratum with only 2 rows -> strips idx==-1 sentinel and returns INSUFFICIENT_MATCHING_REFERENCE
    res_small = retriever.query(
        backbone_id=BackboneId.DERMFM_ZERO,
        z_joint=z_train[18],
        modality=Modality.DERMOSCOPIC,
        anatomical_domain=AnatomicalDomain.ACRAL_GLABROUS,
        fst_stratum=FSTStratum.UNKNOWN_FST,
    )
    assert res_small.support_status == RetrievalSupportStatus.INSUFFICIENT_MATCHING_REFERENCE
    assert res_small.neighbors == []


def test_shift_conformal_wcp_and_online_aci_behavior():
    import pandas as pd
    from backend.services.shift_conformal import (
        run_online_aci_simulation,
        weighted_conformal_quantile,
    )

    # 1. Equal weights collapse identically to exact Vovk S_(k)
    scores = np.linspace(0.01, 0.22, 22)
    q_eq = weighted_conformal_quantile(scores, np.ones(22), test_weight=1.0, alpha=0.10)
    q_vovk, _ = _finite_sample_quantile(scores, alpha=0.10)
    assert q_eq == pytest.approx(q_vovk, abs=1e-9)

    # 2. Extreme test weight pushes weighted quantile conservatively to 1.0
    q_hi = weighted_conformal_quantile(scores, np.ones(22), test_weight=100.0, alpha=0.05)
    assert q_hi == 1.0

    # 3. Online ACI reduces alpha_t and improves coverage under sustained external shift (delay=10)
    rng = np.random.default_rng(12)
    n_cal = 120
    cal_df = pd.DataFrame(
        {
            "patient_uid": [f"C_{i}" for i in range(n_cal)],
            "modality": [Modality.CLINICAL.value] * n_cal,
            "anatomical_domain": [AnatomicalDomain.NON_ACRAL_CUTANEOUS.value] * n_cal,
            "fst_clinician": [2] * n_cal,
            "malignancy_binary": [1] * 60 + [0] * 60,
            "p_mal": np.concatenate(
                [rng.uniform(0.65, 0.98, 60), rng.uniform(0.02, 0.35, 60)]
            ),
        }
    )
    n_tgt = 140
    tgt_df = pd.DataFrame(
        {
            "patient_uid": [f"T_{i}" for i in range(n_tgt)],
            "modality": [Modality.CLINICAL.value] * n_tgt,
            "anatomical_domain": [AnatomicalDomain.NON_ACRAL_CUTANEOUS.value] * n_tgt,
            "fst_clinician": [5] * n_tgt,
            "malignancy_binary": [1] * 70 + [0] * 70,
            # Shifted lower malignancy probabilities -> severe miscoverage without ACI
            "p_mal": np.concatenate(
                [rng.uniform(0.10, 0.55, 70), rng.uniform(0.02, 0.40, 70)]
            ),
        }
    )
    res_aci = run_online_aci_simulation(
        cal_df, tgt_df, alpha_fn=0.05, alpha_fp=0.15, gamma=0.02, delay=10, n_perms=5, seed=42
    )
    assert res_aci["final_alpha_mean"] < 0.05
    assert res_aci["sensitivity_mean"] > 0.75


def test_online_aci_selective_labeling_vs_ipw_audit():
    import pandas as pd
    from backend.services.shift_conformal import run_online_aci_simulation

    rng = np.random.default_rng(7)
    n_cal = 120
    cal_df = pd.DataFrame(
        {
            "patient_uid": [f"C_{i}" for i in range(n_cal)],
            "modality": [Modality.CLINICAL.value] * n_cal,
            "anatomical_domain": [AnatomicalDomain.NON_ACRAL_CUTANEOUS.value] * n_cal,
            "fst_clinician": [2] * n_cal,
            "malignancy_binary": [1] * 60 + [0] * 60,
            "p_mal": np.concatenate(
                [rng.uniform(0.65, 0.98, 60), rng.uniform(0.02, 0.35, 60)]
            ),
        }
    )
    n_tgt = 240
    tgt_df = pd.DataFrame(
        {
            "patient_uid": [f"T_{i}" for i in range(n_tgt)],
            "modality": [Modality.CLINICAL.value] * n_tgt,
            "anatomical_domain": [AnatomicalDomain.NON_ACRAL_CUTANEOUS.value] * n_tgt,
            "fst_clinician": [5] * n_tgt,
            "malignancy_binary": [1] * 120 + [0] * 120,
            "p_mal": np.concatenate(
                [rng.uniform(0.10, 0.65, 120), rng.uniform(0.02, 0.45, 120)]
            ),
        }
    )
    naive = run_online_aci_simulation(
        cal_df, tgt_df, alpha_fn=0.05, alpha_fp=0.15, gamma=0.01, delay=10, n_perms=10, seed=42,
        feedback_mode="naive_selective",
    )
    ipw = run_online_aci_simulation(
        cal_df, tgt_df, alpha_fn=0.05, alpha_fp=0.15, gamma=0.01, delay=10, n_perms=10, seed=42,
        feedback_mode="ipw_audit", audit_rate=0.20,
    )
    # Naive selective labeling never sees discharged FNs -> alpha_t drifts upward and sensitivity drops
    assert naive["final_alpha_mean"] > 0.05
    assert ipw["sensitivity_mean"] > naive["sensitivity_mean"]
    assert ipw["n_discharges_audited_mean"] > 0.0
    assert ipw["effective_specificity_mean"] < ipw["specificity_mean"]
    assert ipw["effective_referral_mean"] > ipw["referral_mean"]
    assert ipw["clip_lower"] == -1.0


def test_ess_gated_dr_aci_unbiasedness_routing_and_variance_reduction():
    import pandas as pd
    from backend.services.shift_conformal import (
        run_dr_aci_simulation,
        run_ess_gated_shift_controller,
        run_online_aci_simulation,
    )

    # 1. Exact AIPW conditional expectation unbiasedness test across miscalibrated p_hat
    rng = np.random.default_rng(123)
    alpha_fn = 0.05
    audit_rate = 0.10
    for y_true in (0, 1):
        for p_hat in (0.05, 0.35, 0.85):  # arbitrarily miscalibrated control variates
            a_draws = (rng.random(200_000) < audit_rate).astype(np.float64)
            aipw_vals = -(1.0 - alpha_fn) * (p_hat + (a_draws / audit_rate) * (y_true - p_hat))
            expected = -y_true * (1.0 - alpha_fn)
            assert np.mean(aipw_vals) == pytest.approx(expected, abs=0.025)

    # 2. Synthetic source/target DataFrames for routing and variance-reduction checks
    n_cal = 120
    cal_df = pd.DataFrame(
        {
            "patient_uid": [f"C_{i}" for i in range(n_cal)],
            "modality": [Modality.CLINICAL.value] * n_cal,
            "anatomical_domain": [AnatomicalDomain.NON_ACRAL_CUTANEOUS.value] * n_cal,
            "fst_clinician": [2] * n_cal,
            "malignancy_binary": [1] * 60 + [0] * 60,
            "p_mal": np.concatenate(
                [rng.uniform(0.65, 0.98, 60), rng.uniform(0.02, 0.35, 60)]
            ),
            "z_joint": [rng.normal(0.0, 1.0, size=8).astype(np.float32) for _ in range(n_cal)],
        }
    )
    n_tgt = 200
    tgt_df = pd.DataFrame(
        {
            "patient_uid": [f"T_{i}" for i in range(n_tgt)],
            "modality": [Modality.CLINICAL.value] * n_tgt,
            "anatomical_domain": [AnatomicalDomain.NON_ACRAL_CUTANEOUS.value] * n_tgt,
            "fst_clinician": [5] * n_tgt,
            "malignancy_binary": [1] * 100 + [0] * 100,
            "p_mal": np.concatenate(
                [rng.uniform(0.15, 0.70, 100), rng.uniform(0.02, 0.45, 100)]
            ),
            "z_joint": [rng.normal(3.0, 1.0, size=8).astype(np.float32) for _ in range(n_tgt)],
        }
    )

    # High-ESS mocked WCP result routes to WCP_ZERO_LABEL (0 audits)
    high_ess_wcp = {
        "ess_ratio_all": 0.15,
        "ess_source_all": 150.0,
        "domain_clf_auroc": 0.92,
        "wcp_label_free": {
            "sensitivity": 0.96,
            "specificity": 0.25,
            "abstention_rate": 0.55,
            "referral_burden": 0.65,
        },
    }
    routed_wcp = run_ess_gated_shift_controller(
        cal_df, tgt_df, wcp_result=high_ess_wcp, audit_rate=0.10, n_perms=5, seed=42
    )
    assert routed_wcp["routed_method"] == "WCP_ZERO_LABEL"
    assert routed_wcp["gate_passed"] is True
    assert routed_wcp["n_discharges_audited_mean"] == 0.0

    # Low-ESS mocked WCP result routes to DR_ACI_BANK
    low_ess_wcp = {
        "ess_ratio_all": 0.03,
        "ess_source_all": 30.0,
        "domain_clf_auroc": 0.999,
        "wcp_label_free": {
            "sensitivity": 1.0,
            "specificity": 0.0,
            "abstention_rate": 0.99,
            "referral_burden": 1.0,
        },
    }
    routed_dr = run_ess_gated_shift_controller(
        cal_df, tgt_df, wcp_result=low_ess_wcp, audit_rate=0.10, delay=10, n_perms=10, seed=42
    )
    assert routed_dr["routed_method"] == "DR_ACI_BANK"
    assert routed_dr["gate_passed"] is False

    # DR-ACI+Bank beats naive_selective sensitivity and lowers SD vs unscaled IPW-ACI
    naive = run_online_aci_simulation(
        cal_df, tgt_df, alpha_fn=0.05, alpha_fp=0.15, gamma=0.01, delay=10, n_perms=15, seed=42,
        feedback_mode="naive_selective",
    )
    ipw = run_online_aci_simulation(
        cal_df, tgt_df, alpha_fn=0.05, alpha_fp=0.15, gamma=0.01, delay=10, n_perms=15, seed=42,
        feedback_mode="ipw_audit", audit_rate=0.10,
    )
    dr = run_dr_aci_simulation(
        cal_df, tgt_df, alpha_fn=0.05, alpha_fp=0.15, alpha0=0.01, gamma=0.01, audit_rate=0.10,
        delay=10, n_perms=15, seed=42, variance_scale_step=True, use_online_target_bank=True,
    )
    assert dr["sensitivity_mean"] > naive["sensitivity_mean"]
    assert dr["sensitivity_sd"] <= ipw["sensitivity_sd"] + 1e-6
    assert dr["target_bank_active_frac_mean"] > 0.0
    assert dr["gamma_eff"] == pytest.approx(0.01 * np.sqrt(0.10), abs=1e-9)
