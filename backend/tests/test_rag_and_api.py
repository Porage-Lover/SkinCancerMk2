from __future__ import annotations

import base64
import io
import json
from typing import Any

import numpy as np
import pytest
import requests
from fastapi.testclient import TestClient
from PIL import Image

from backend.core.dependencies import get_registry
from backend.core.schemas import (
    AnalyzeResponse,
    AnatomicalDomain,
    AnatomicalSite,
    BackboneId,
    ChecklistUsed,
    ConceptChecklistResult,
    ConformalResult,
    DX11Class,
    FSTStratum,
    Modality,
    QCGateResult,
    QCStatus,
    RetrievalResult,
    RetrievalSupportStatus,
    ScribeReport,
    TriageAction,
)
from backend.main import app
from backend.services.rag_scribe import (
    RetrievedChunk,
    generate_scribe_report,
)


def _sample_analysis(modality: Modality = Modality.DERMOSCOPIC) -> AnalyzeResponse:
    return AnalyzeResponse(
        backbone_id=BackboneId.DERMFM_ZERO,
        modality=modality,
        anatomical_site=AnatomicalSite.TORSO,
        anatomical_domain=AnatomicalDomain.NON_ACRAL_CUTANEOUS,
        fst_stratum=FSTStratum.FST_I_III,
        p_mal=0.712,
        predicted_11class=DX11Class.MEL,
        class_11_probs={DX11Class.MEL: 0.712, DX11Class.NV: 0.288},
        qc=QCGateResult(
            status=QCStatus.PASS,
            mask_area_ratio=0.31,
            sigma_roi_sq=118.4,
            q_art=0.08,
            ruler_head_trained=False,
            flagged_artifacts=[],
        ),
        concepts=ConceptChecklistResult(
            checklist_used=ChecklistUsed.NONE_CLINICAL_ONLY
            if modality == Modality.CLINICAL
            else ChecklistUsed.DERM7PT,
            concepts=[],
        ),
        conformal=ConformalResult(
            stratum_key="DERMOSCOPIC|NON_ACRAL_CUTANEOUS",
            prediction_set=["malignant"],
            triage_action=TriageAction.HIGH_RISK_BIOPSY_RECOMMENDED,
            q_hat_malignant=0.81,
            q_hat_benign=0.22,
            alpha_fn=0.05,
            alpha_fp=0.15,
            n_cal_malignant=64,
            n_cal_benign=140,
            small_sample_clamped=False,
        ),
        retrieval=RetrievalResult(
            support_status=RetrievalSupportStatus.INSUFFICIENT_MATCHING_REFERENCE,
            fst_filter_applied=False,
            cutoff_used=0.41,
            neighbors=[],
        ),
        triage_action=TriageAction.HIGH_RISK_BIOPSY_RECOMMENDED,
    )


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="aad_mel_2019_p214",
            source_document="aad-melanoma.pdf",
            page_label="214",
            text=(
                "Wide excision with a 1.0 cm margin is recommended for primary melanoma "
                "with Breslow thickness <= 1.0 mm (AAD 2019, v2.2025, Sec. 4.2, p. 214)."
            ),
        ),
        RetrievedChunk(
            chunk_id="nccn_mel_2025_p12",
            source_document="nccn-cutaneous-melanoma.pdf",
            page_label="12",
            text="Suspicious pigmented lesions warrant excisional biopsy with narrow margins.",
        ),
    ]


def _encode_png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_rag_verifier_accepts_percentages_years_versions_and_guideline_chunk_numbers():
    analysis = _sample_analysis()
    chunks = _sample_chunks()

    valid_json = {
        "summary": (
            "Structured dermoscopic evaluation estimates malignancy probability 71.2% "
            "with high-risk biopsy referral grounded in AAD 2019 and NCCN guidelines."
        ),
        "evidence_summary_bullets": [
            "Calibrated malignancy probability is 71.2% with 95% CI conformal alpha_fn=0.05 (n_cal_malignant=64).",
            "AAD 2019 (v2.2025, Sec. 4.2, p. 214) cites 1.0 cm excision margin for <= 1.0 mm lesions.",
        ],
        "citations": [
            {
                "chunk_id": "aad_mel_2019_p214",
                "source_document": "aad-melanoma.pdf",
                "page_label": "214",
                "verbatim_excerpt": "Wide excision with a 1.0 cm margin is recommended for primary melanoma",
            }
        ],
        "verified_substring_lock": True,
        "used_deterministic_fallback": False,
    }

    def _mock_llm(_system: str, _prompt: str, _schema: dict[str, Any]) -> str:
        return json.dumps(valid_json)

    report = generate_scribe_report(analysis, chunks=chunks, llm_callable=_mock_llm)
    assert isinstance(report, ScribeReport)
    assert report.verified_substring_lock is True
    assert report.used_deterministic_fallback is False


def test_rag_verifier_rejects_hallucinated_numbers_bad_excerpts_and_offline_ollama():
    analysis = _sample_analysis()
    chunks = _sample_chunks()

    # 1. Hallucinated float (88.4%) triggers fallback
    bad_num_json = {
        "summary": "Melanoma probability is high according to retrieved evidence.",
        "evidence_summary_bullets": [
            "Observed 88.4% risk of sentinel node positivity.",
        ],
        "citations": [
            {
                "chunk_id": "aad_mel_2019_p214",
                "source_document": "aad-melanoma.pdf",
                "page_label": "214",
                "verbatim_excerpt": "Wide excision with a 1.0 cm margin is recommended for primary melanoma",
            }
        ],
        "verified_substring_lock": True,
        "used_deterministic_fallback": False,
    }
    report_num = generate_scribe_report(
        analysis, chunks=chunks, llm_callable=lambda *_: json.dumps(bad_num_json)
    )
    assert report_num.used_deterministic_fallback is True
    assert report_num.verified_substring_lock is True
    assert len(report_num.citations) >= 1

    # 2. Non-verbatim altered excerpt triggers fallback
    bad_excerpt_json = {
        "summary": "Melanoma biopsy recommended based on structured outputs.",
        "evidence_summary_bullets": ["Calibrated malignancy score is 71.2%."],
        "citations": [
            {
                "chunk_id": "aad_mel_2019_p214",
                "source_document": "aad-melanoma.pdf",
                "page_label": "214",
                "verbatim_excerpt": "Fabricated excision margin recommendation not present in chunk",
            }
        ],
        "verified_substring_lock": True,
        "used_deterministic_fallback": False,
    }
    report_exc = generate_scribe_report(
        analysis, chunks=chunks, llm_callable=lambda *_: json.dumps(bad_excerpt_json)
    )
    assert report_exc.used_deterministic_fallback is True

    # 3. Offline Ollama ConnectionError falls back cleanly
    def _offline_llm(*_args):
        raise requests.ConnectionError("Connection refused")

    report_off = generate_scribe_report(analysis, chunks=chunks, llm_callable=_offline_llm)
    assert report_off.used_deterministic_fallback is True
    assert report_off.verified_substring_lock is True


def test_analyze_and_scribe_api_endpoints_end_to_end():
    registry = get_registry()
    registry.configure_for_testing()
    client = TestClient(app)

    sharp_arr = np.random.default_rng(55).integers(15, 240, size=(128, 128, 3), dtype=np.uint8)
    sharp_b64 = _encode_png_b64(sharp_arr)

    # 1. Subungual site short-circuits immediately to OUT_OF_SCOPE_SPECIALIST_REFERRAL
    resp_oos = client.post(
        "/api/analyze",
        json={
            "derm_image_base64": sharp_b64,
            "backbone_id": "dermfm_zero",
            "metadata": {
                "age": 54,
                "sex": "female",
                "anatomical_site": "subungual",
            },
        },
    )
    assert resp_oos.status_code == 200
    data_oos = AnalyzeResponse.model_validate(resp_oos.json())
    assert data_oos.triage_action == TriageAction.OUT_OF_SCOPE_SPECIALIST_REFERRAL
    assert data_oos.concepts.checklist_used == ChecklistUsed.NONE_OUT_OF_SCOPE

    # 2. Completely flat/blurry blank image flags QC RETAKE_REQUIRED as non-blocking feedback
    #    while still returning calibrated probability and conformal triage (never suppressing cancers)
    blank_arr = np.full((128, 128, 3), 120, dtype=np.uint8)
    resp_blur = client.post(
        "/api/analyze",
        json={
            "derm_image_base64": _encode_png_b64(blank_arr),
            "backbone_id": "dinov2_vitb14",
            "metadata": {"age": 40, "sex": "male", "anatomical_site": "torso"},
        },
    )
    assert resp_blur.status_code == 200
    data_blur = AnalyzeResponse.model_validate(resp_blur.json())
    assert data_blur.qc.status == QCStatus.RETAKE_REQUIRED
    assert data_blur.p_mal is not None
    assert data_blur.conformal is not None
    assert data_blur.triage_action != TriageAction.RETAKE_REQUIRED

    # 3. Clinical-only textured lesion returns modality=clinical and NONE_CLINICAL_ONLY
    resp_clin = client.post(
        "/api/analyze",
        json={
            "clin_image_base64": sharp_b64,
            "backbone_id": "dermlip_panderm",
            "metadata": {
                "age": 61,
                "sex": "male",
                "anatomical_site": "head_neck",
                "fst_clinician": 5,
            },
        },
    )
    assert resp_clin.status_code == 200
    data_clin = AnalyzeResponse.model_validate(resp_clin.json())
    assert data_clin.modality == Modality.CLINICAL
    assert data_clin.concepts.checklist_used == ChecklistUsed.NONE_CLINICAL_ONLY
    assert data_clin.concepts.concepts == []

    # 4. Dermoscopic palm lesion runs BRAAFF and feeds cleanly into POST /api/scribe
    resp_derm = client.post(
        "/api/analyze",
        json={
            "derm_image_base64": sharp_b64,
            "backbone_id": "dermfm_zero",
            "metadata": {"age": 52, "sex": "female", "anatomical_site": "palm"},
        },
    )
    assert resp_derm.status_code == 200
    data_derm = AnalyzeResponse.model_validate(resp_derm.json())
    assert data_derm.concepts.checklist_used == ChecklistUsed.BRAAFF
    assert len(data_derm.concepts.concepts) == 6

    resp_scribe = client.post("/api/scribe", json={"analysis": data_derm.model_dump(mode="json")})
    assert resp_scribe.status_code == 200
    scribe_report = ScribeReport.model_validate(resp_scribe.json())
    assert scribe_report.verified_substring_lock is True


def test_rag_category_routing_plan_separates_cancers_and_benign_surveillance():
    from backend.services.rag_scribe import GUIDELINE_SOURCE_FAMILIES, GuidelineRetriever

    # 1. BCC -> only BCC PDFs (when BCC is top guideline family)
    a_bcc = _sample_analysis().model_copy(
        update={
            "predicted_11class": DX11Class.BCC,
            "class_11_probs": {DX11Class.BCC: 0.65, DX11Class.NV: 0.35},
        }
    )
    route_bcc, _, allowed_bcc = GuidelineRetriever.build_routing_plan(a_bcc)
    assert route_bcc == "cancer_bcc"
    assert allowed_bcc == GUIDELINE_SOURCE_FAMILIES["bcc"]

    # 1b. Split squamous-spectrum probabilities (sccka + akiec > bcc) route to squamous family
    a_scc = _sample_analysis().model_copy(
        update={
            "predicted_11class": DX11Class.BCC,
            "class_11_probs": {DX11Class.BCC: 0.30, DX11Class.SCCKA: 0.28, DX11Class.AKIEC: 0.19, DX11Class.NV: 0.23},
        }
    )
    route_scc, _, allowed_scc = GuidelineRetriever.build_routing_plan(a_scc)
    assert route_scc == "cancer_sccka"
    assert allowed_scc == GUIDELINE_SOURCE_FAMILIES["sccka"]

    # 2. LOW_RISK_MONITOR benign nevus -> benign surveillance in aad-melanoma.pdf (not excision staging)
    a_nv = _sample_analysis().model_copy(
        update={
            "predicted_11class": DX11Class.NV,
            "class_11_probs": {DX11Class.NV: 0.85, DX11Class.MEL: 0.15},
            "triage_action": TriageAction.LOW_RISK_MONITOR,
        }
    )
    route_nv, q_nv, allowed_nv = GuidelineRetriever.build_routing_plan(a_nv)
    assert route_nv == "benign_surveillance"
    assert allowed_nv == frozenset({"aad-melanoma.pdf"})
    assert "monitoring" in q_nv


def test_benign_surveillance_invasive_filter_excludes_surgical_terms():
    from backend.services.rag_scribe import (
        BENIGN_SURVEILLANCE_EXCERPT,
        DIAGNOSTIC_EVALUATION_EXCERPT,
        INVASIVE_SURGICAL_RE,
    )

    assert INVASIVE_SURGICAL_RE.search("Wide local excision with 1 cm margins and SLNB staging is advised.")
    assert INVASIVE_SURGICAL_RE.search("Consider Mohs micrographic surgery or adjuvant radiotherapy.")
    assert not INVASIVE_SURGICAL_RE.search(BENIGN_SURVEILLANCE_EXCERPT)
    assert not INVASIVE_SURGICAL_RE.search(DIAGNOSTIC_EVALUATION_EXCERPT)


def test_draft15_safety_invariants_summary_verifier_mal_oth_and_retrieval():
    from backend.services.phenotype_retrieval import MALIGNANT_DX_LABELS
    from backend.services.rag_scribe import GuidelineRetriever, verify_scribe_report

    # 1. mal_oth must be treated as malignant in retrieval quarantine and NEVER routed to benign surveillance
    assert "mal_oth" in MALIGNANT_DX_LABELS
    a_mal_oth = _sample_analysis().model_copy(
        update={
            "predicted_11class": DX11Class.MAL_OTH,
            "class_11_probs": {DX11Class.MAL_OTH: 0.72, DX11Class.NV: 0.28},
            "triage_action": TriageAction.LOW_RISK_MONITOR,
        }
    )
    route_mo, _, _ = GuidelineRetriever.build_routing_plan(a_mal_oth)
    assert route_mo == "diagnostic_evaluation"

    # 2. verify_scribe_report must reject hallucinated numbers inside report.summary (not just bullets)
    analysis = _sample_analysis()
    chunks = _sample_chunks()
    bad_summary = ScribeReport(
        summary="Estimated 99.4% 5-year survival after excision.",
        evidence_summary_bullets=["Calibrated malignancy probability is 71.2%."],
        citations=[
            {
                "chunk_id": "aad_mel_2019_p214",
                "source_document": "aad-melanoma.pdf",
                "page_label": "214",
                "verbatim_excerpt": "Wide excision with a 1.0 cm margin is recommended for primary melanoma",
            }
        ],
        verified_substring_lock=True,
        used_deterministic_fallback=False,
    )
    assert verify_scribe_report(bad_summary, analysis, chunks) is False
