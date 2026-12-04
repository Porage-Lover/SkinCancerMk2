import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.core.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    AnatomicalDomain,
    AnatomicalSite,
    Arm2FrontierVLMPayload,
    BackboneId,
    ChecklistUsed,
    ClinicianAssessment,
    ClinicianTier,
    ConformalResult,
    ConceptChecklistResult,
    ConceptPrediction,
    DX11Class,
    FSTStratum,
    MasterIndexRow,
    Modality,
    PatientMetadata,
    QCStatus,
    QCGateResult,
    RetrievalResult,
    RetrievalSupportStatus,
    Sex,
    StudyArm,
    SubmitInitialResponse,
    TriageAction,
    build_conformal_stratum_key,
    derive_anatomical_domain,
    derive_fst_stratum,
)
from backend.main import app


def _dummy_b64(label: str = "img") -> str:
    return f"data:image/png;base64,dummy_{label}"


def test_anatomical_routing_three_way():
    assert derive_anatomical_domain(AnatomicalSite.PALM) == AnatomicalDomain.ACRAL_GLABROUS
    assert derive_anatomical_domain(AnatomicalSite.SOLE) == AnatomicalDomain.ACRAL_GLABROUS

    assert (
        derive_anatomical_domain(AnatomicalSite.SUBUNGUAL)
        == AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL
    )
    assert (
        derive_anatomical_domain(AnatomicalSite.MUCOSAL)
        == AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL
    )

    for site in (
        AnatomicalSite.TORSO,
        AnatomicalSite.HEAD_NECK,
        AnatomicalSite.UPPER_EXTREMITY,
        AnatomicalSite.LOWER_EXTREMITY,
        AnatomicalSite.ANOGENITAL_CUTANEOUS,
        AnatomicalSite.OTHER_CUTANEOUS,
    ):
        assert derive_anatomical_domain(site) == AnatomicalDomain.NON_ACRAL_CUTANEOUS


def test_rejects_independent_is_acral_and_domain_spoofing():
    with pytest.raises(ValidationError):
        PatientMetadata(
            age=54,
            sex=Sex.FEMALE,
            anatomical_site=AnatomicalSite.TORSO,
            is_acral=True,
        )

    with pytest.raises(ValidationError):
        PatientMetadata(
            age=54,
            sex=Sex.FEMALE,
            anatomical_site=AnatomicalSite.TORSO,
            anatomical_domain=AnatomicalDomain.ACRAL_GLABROUS,
        )

    meta = PatientMetadata(
        age=62,
        sex=Sex.MALE,
        anatomical_site=AnatomicalSite.SOLE,
    )
    assert meta.anatomical_domain == AnatomicalDomain.ACRAL_GLABROUS
    roundtrip = PatientMetadata.model_validate(meta.model_dump())
    assert roundtrip.anatomical_domain == AnatomicalDomain.ACRAL_GLABROUS


def test_zero_image_payload_rejected_and_modality_derived():
    meta = PatientMetadata(
        age=45,
        sex=Sex.MALE,
        anatomical_site=AnatomicalSite.TORSO,
    )

    with pytest.raises(ValidationError):
        AnalyzeRequest(
            derm_image_base64=None,
            clin_image_base64=None,
            metadata=meta,
        )

    with pytest.raises(ValidationError):
        AnalyzeRequest(
            derm_image_base64="   ",
            clin_image_base64="   ",
            metadata=meta,
        )

    req_derm = AnalyzeRequest(
        derm_image_base64=_dummy_b64("derm"),
        clin_image_base64=None,
        metadata=meta,
    )
    assert req_derm.modality == Modality.DERMOSCOPIC

    req_clin = AnalyzeRequest(
        derm_image_base64=None,
        clin_image_base64=_dummy_b64("clin"),
        metadata=meta,
    )
    assert req_clin.modality == Modality.CLINICAL

    req_paired = AnalyzeRequest(
        derm_image_base64=_dummy_b64("derm"),
        clin_image_base64=_dummy_b64("clin"),
        metadata=meta,
    )
    assert req_paired.modality == Modality.PAIRED
    assert AnalyzeRequest.model_validate(req_paired.model_dump()).modality == Modality.PAIRED

    with pytest.raises(ValidationError):
        AnalyzeRequest(
            derm_image_base64=_dummy_b64("derm"),
            clin_image_base64=None,
            modality=Modality.CLINICAL,
            metadata=meta,
        )


def test_skin_tone_schema_isolation():
    milk_only = PatientMetadata(
        age=50,
        sex=Sex.FEMALE,
        anatomical_site=AnatomicalSite.UPPER_EXTREMITY,
        milk_tone_inverted=0,
        fst_clinician=None,
    )
    assert milk_only.fst_clinician is None
    assert milk_only.milk_tone_inverted == 0
    assert milk_only.fst_stratum == FSTStratum.UNKNOWN_FST
    assert derive_fst_stratum(None) == FSTStratum.UNKNOWN_FST

    fst_dark = PatientMetadata(
        age=50,
        sex=Sex.FEMALE,
        anatomical_site=AnatomicalSite.UPPER_EXTREMITY,
        fst_clinician=5,
    )
    assert fst_dark.milk_tone_inverted is None
    assert fst_dark.fst_stratum == FSTStratum.FST_IV_VI

    for bad_fst in (0, 7):
        with pytest.raises(ValidationError):
            PatientMetadata(
                age=50,
                sex=Sex.FEMALE,
                anatomical_site=AnatomicalSite.TORSO,
                fst_clinician=bad_fst,
            )

    for bad_milk in (-1, 6):
        with pytest.raises(ValidationError):
            PatientMetadata(
                age=50,
                sex=Sex.FEMALE,
                anatomical_site=AnatomicalSite.TORSO,
                milk_tone_inverted=bad_milk,
            )


def test_conformal_stratum_keys_preserve_modality_separation_and_tier_a_rules():
    paired_key = build_conformal_stratum_key(
        modality=Modality.PAIRED,
        anatomical_domain=AnatomicalDomain.NON_ACRAL_CUTANEOUS,
        fst_stratum=FSTStratum.FST_I_III,
        fst_stratified_dermoscopy_enabled=False,
    )
    derm_key = build_conformal_stratum_key(
        modality=Modality.DERMOSCOPIC,
        anatomical_domain=AnatomicalDomain.NON_ACRAL_CUTANEOUS,
        fst_stratum=FSTStratum.FST_I_III,
        fst_stratified_dermoscopy_enabled=False,
    )
    assert paired_key == "PAIRED|NON_ACRAL_CUTANEOUS"
    assert derm_key == "DERMOSCOPIC|NON_ACRAL_CUTANEOUS"
    assert paired_key != derm_key

    derm_tier_b = build_conformal_stratum_key(
        modality=Modality.DERMOSCOPIC,
        anatomical_domain=AnatomicalDomain.NON_ACRAL_CUTANEOUS,
        fst_stratum=FSTStratum.FST_I_III,
        fst_stratified_dermoscopy_enabled=True,
    )
    assert derm_tier_b == "DERMOSCOPIC|FST_I_III_NON_ACRAL"

    clin_key = build_conformal_stratum_key(
        modality=Modality.CLINICAL,
        anatomical_domain=AnatomicalDomain.NON_ACRAL_CUTANEOUS,
        fst_stratum=FSTStratum.FST_IV_VI,
        fst_stratified_dermoscopy_enabled=False,
    )
    assert clin_key == "CLINICAL|FST_IV_VI_NON_ACRAL"

    acral_derm = build_conformal_stratum_key(
        modality=Modality.DERMOSCOPIC,
        anatomical_domain=AnatomicalDomain.ACRAL_GLABROUS,
        fst_stratum=FSTStratum.FST_IV_VI,
        fst_stratified_dermoscopy_enabled=True,
    )
    acral_clin = build_conformal_stratum_key(
        modality=Modality.CLINICAL,
        anatomical_domain=AnatomicalDomain.ACRAL_GLABROUS,
        fst_stratum=FSTStratum.UNKNOWN_FST,
        fst_stratified_dermoscopy_enabled=False,
    )
    assert acral_derm == "DERMOSCOPIC|ACRAL_GLABROUS"
    assert acral_clin == "CLINICAL|ACRAL_GLABROUS"

    with pytest.raises(ValueError):
        build_conformal_stratum_key(
            modality=Modality.DERMOSCOPIC,
            anatomical_domain=AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL,
            fst_stratum=FSTStratum.UNKNOWN_FST,
        )


def test_analyze_response_clinical_concept_gating_and_out_of_scope_short_circuit():
    qc_pass = QCGateResult(
        status=QCStatus.PASS,
        mask_area_ratio=0.22,
        sigma_roi_sq=142.5,
        q_art=0.12,
        ruler_head_trained=False,
        flagged_artifacts=[],
    )
    retrieval_empty = RetrievalResult(
        support_status=RetrievalSupportStatus.INSUFFICIENT_MATCHING_REFERENCE,
        fst_filter_applied=False,
        cutoff_used=0.42,
        neighbors=[],
    )
    conformal_ok = ConformalResult(
        stratum_key="CLINICAL|FST_I_III_NON_ACRAL",
        prediction_set=["malignant"],
        triage_action=TriageAction.HIGH_RISK_BIOPSY_RECOMMENDED,
        q_hat_malignant=0.81,
        q_hat_benign=0.24,
        alpha_fn=0.05,
        alpha_fp=0.10,
        n_cal_malignant=42,
        n_cal_benign=110,
        small_sample_clamped=False,
    )

    with pytest.raises(ValidationError):
        AnalyzeResponse(
            backbone_id=BackboneId.DERMFM_ZERO,
            modality=Modality.CLINICAL,
            anatomical_site=AnatomicalSite.TORSO,
            anatomical_domain=AnatomicalDomain.NON_ACRAL_CUTANEOUS,
            fst_stratum=FSTStratum.FST_I_III,
            p_mal=0.84,
            predicted_11class=DX11Class.MEL,
            class_11_probs={DX11Class.MEL: 0.84},
            qc=qc_pass,
            concepts=ConceptChecklistResult(
                checklist_used=ChecklistUsed.DERM7PT,
                concepts=[
                    ConceptPrediction(
                        name="blue_whitish_veil",
                        probability=0.71,
                        ci_low=0.62,
                        ci_high=0.79,
                        weight=2.0,
                    )
                ],
            ),
            conformal=conformal_ok,
            retrieval=retrieval_empty,
            triage_action=TriageAction.HIGH_RISK_BIOPSY_RECOMMENDED,
        )

    valid_clinical = AnalyzeResponse(
        backbone_id=BackboneId.DERMFM_ZERO,
        modality=Modality.CLINICAL,
        anatomical_site=AnatomicalSite.TORSO,
        anatomical_domain=AnatomicalDomain.NON_ACRAL_CUTANEOUS,
        fst_stratum=FSTStratum.FST_I_III,
        p_mal=0.84,
        predicted_11class=DX11Class.MEL,
        class_11_probs={DX11Class.MEL: 0.84},
        qc=qc_pass,
        concepts=ConceptChecklistResult(
            checklist_used=ChecklistUsed.NONE_CLINICAL_ONLY,
            concepts=[],
        ),
        conformal=conformal_ok,
        retrieval=retrieval_empty,
        triage_action=TriageAction.HIGH_RISK_BIOPSY_RECOMMENDED,
    )
    assert AnalyzeResponse.model_validate(valid_clinical.model_dump()) == valid_clinical

    with pytest.raises(ValidationError):
        AnalyzeResponse(
            backbone_id=BackboneId.DERMFM_ZERO,
            modality=Modality.DERMOSCOPIC,
            anatomical_site=AnatomicalSite.SUBUNGUAL,
            anatomical_domain=AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL,
            fst_stratum=FSTStratum.UNKNOWN_FST,
            p_mal=None,
            qc=qc_pass,
            concepts=ConceptChecklistResult(
                checklist_used=ChecklistUsed.NONE_OUT_OF_SCOPE,
                concepts=[],
            ),
            conformal=None,
            retrieval=retrieval_empty,
            triage_action=TriageAction.HIGH_RISK_BIOPSY_RECOMMENDED,
        )

    valid_oos = AnalyzeResponse(
        backbone_id=BackboneId.DERMFM_ZERO,
        modality=Modality.DERMOSCOPIC,
        anatomical_site=AnatomicalSite.SUBUNGUAL,
        anatomical_domain=AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL,
        fst_stratum=FSTStratum.UNKNOWN_FST,
        p_mal=None,
        qc=qc_pass,
        concepts=ConceptChecklistResult(
            checklist_used=ChecklistUsed.NONE_OUT_OF_SCOPE,
            concepts=[],
        ),
        conformal=None,
        retrieval=retrieval_empty,
        triage_action=TriageAction.OUT_OF_SCOPE_SPECIALIST_REFERRAL,
    )
    assert valid_oos.triage_action == TriageAction.OUT_OF_SCOPE_SPECIALIST_REFERRAL


def test_master_index_row_enforces_biopsy_and_lodo_invariants():
    with pytest.raises(ValidationError):
        MasterIndexRow(
            lesion_uid="pad_001",
            patient_uid="pat_001",
            has_explicit_patient_id=True,
            source_dataset="pad_ufes_20",
            modality=Modality.CLINICAL,
            clin_image_path="data/raw/pad_ufes_20/img1.png",
            sex=Sex.FEMALE,
            anatomical_site=AnatomicalSite.TORSO,
            biopsy_proven=False,
            malignancy_binary=0,
            split="cal",
        )

    with pytest.raises(ValidationError):
        MasterIndexRow(
            lesion_uid="pad_002",
            patient_uid="pat_002",
            has_explicit_patient_id=True,
            source_dataset="pad_ufes_20",
            modality=Modality.CLINICAL,
            clin_image_path="data/raw/pad_ufes_20/img2.png",
            sex=Sex.MALE,
            anatomical_site=AnatomicalSite.HEAD_NECK,
            biopsy_proven=False,
            malignancy_binary=0,
            split="test",
        )

    aux_row = MasterIndexRow(
        lesion_uid="pad_003",
        patient_uid="pat_003",
        has_explicit_patient_id=True,
        source_dataset="pad_ufes_20",
        modality=Modality.CLINICAL,
        clin_image_path="data/raw/pad_ufes_20/img3.png",
        sex=Sex.MALE,
        anatomical_site=AnatomicalSite.HEAD_NECK,
        biopsy_proven=False,
        malignancy_binary=0,
        split="unbiopsied_aux",
    )
    assert aux_row.split == "unbiopsied_aux"

    for tier_b in ("mra_midas", "ddi", "ddi2"):
        with pytest.raises(ValidationError):
            MasterIndexRow(
                lesion_uid=f"{tier_b}_001",
                patient_uid=f"{tier_b}_pat_001",
                has_explicit_patient_id=True,
                source_dataset=tier_b,
                modality=Modality.CLINICAL,
                clin_image_path=f"data/raw/{tier_b}/img.png",
                sex=Sex.FEMALE,
                anatomical_site=AnatomicalSite.UPPER_EXTREMITY,
                fst_clinician=5,
                biopsy_proven=True,
                malignancy_binary=1,
                split="train",
            )


def test_study_arm1_auto_complete_invariant():
    with pytest.raises(ValidationError):
        SubmitInitialResponse(
            session_id="sess_1",
            case_id="case_001",
            assigned_arm=StudyArm.ARM1_UNAIDED,
            auto_completed=False,
            next_ready=True,
        )

    arm1_ok = SubmitInitialResponse(
        session_id="sess_1",
        case_id="case_001",
        assigned_arm=StudyArm.ARM1_UNAIDED,
        auto_completed=True,
        next_ready=True,
    )
    assert arm1_ok.auto_completed is True

    with pytest.raises(ValidationError):
        SubmitInitialResponse(
            session_id="sess_2",
            case_id="case_001",
            assigned_arm=StudyArm.ARM4_FULL_SYSTEM,
            auto_completed=True,
            next_ready=True,
        )

    arm4_ok = SubmitInitialResponse(
        session_id="sess_2",
        case_id="case_001",
        assigned_arm=StudyArm.ARM4_FULL_SYSTEM,
        auto_completed=False,
        next_ready=False,
    )
    assert arm4_ok.next_ready is False

    vlm_payload = Arm2FrontierVLMPayload(
        provider="gemini",
        model_name="gemini-2.5-pro",
        top_diagnosis="Melanoma",
        confidence_pct=78.0,
        biopsy_recommended=True,
        rationale="Asymmetric pigmented lesion with irregular borders.",
    )
    assert vlm_payload.biopsy_recommended is True


def test_health_endpoint_and_simulate_route_retired():
    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    payload = health_resp.json()
    assert payload["status"] == "ok"
    assert payload["version"] == "2.0.0"
    assert payload["simulate_retired"] is True

    sim_resp = client.post("/api/simulate", json={"image_base64": "x", "mask_base64": "y"})
    assert sim_resp.status_code == 404
