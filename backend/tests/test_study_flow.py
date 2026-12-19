from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from PIL import Image

from backend.core.schemas import (
    AnatomicalDomain,
    AnatomicalSite,
    Arm2FrontierVLMPayload,
    BackboneId,
    ChecklistUsed,
    ClinicianAssessment,
    ClinicianTier,
    ConceptChecklistResult,
    ConformalResult,
    FSTStratum,
    Modality,
    QCGateResult,
    QCStatus,
    RetrievalResult,
    RetrievalSupportStatus,
    StudyArm,
    TriageAction,
    AnalyzeResponse,
)
from backend.main import app
from backend.api.study import configure_study_paths
from backend.services.study_store import (
    StudyStore,
    partition_into_balanced_blocks,
)
from scripts.build_evidence_bank import build_evidence_bank_from_parquet
from scripts.export_predictions import export_predictions
from scripts.precompute_study_cache import precompute_study_cache
from scripts.run_paper_benchmarks import compute_tripod_metrics


def _build_synthetic_study_env(tmp_path: Path, n_cases: int = 12) -> tuple[Path, Path]:
    cache_dir = tmp_path / "study_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "study.db"

    cases = []
    for i in range(n_cases):
        case_id = f"CASE_{i:03d}"
        mal = int(i % 3 == 0)
        mod = Modality.PAIRED if i % 2 == 0 else Modality.CLINICAL
        site = AnatomicalSite.SOLE if i % 6 == 0 else AnatomicalSite.TORSO
        dom = AnatomicalDomain.ACRAL_GLABROUS if site == AnatomicalSite.SOLE else AnatomicalDomain.NON_ACRAL_CUTANEOUS
        fst = FSTStratum.FST_IV_VI if i % 4 == 0 else FSTStratum.FST_I_III

        cases.append(
            {
                "case_id": case_id,
                "lesion_uid": f"lesion_{i}",
                "modality": mod.value,
                "anatomical_site": site.value,
                "anatomical_domain": dom.value,
                "fst_stratum": fst.value,
                "malignancy_binary": mal,
                "age": 45 + i,
                "sex": "female" if i % 2 == 0 else "male",
                "derm_image_base64": "data:image/png;base64,derm" if mod != Modality.CLINICAL else None,
                "clin_image_base64": "data:image/png;base64,clin",
            }
        )
        case_dir = cache_dir / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        arm2 = Arm2FrontierVLMPayload(
            provider="mock",
            model_name="gemini-2.5-pro-mock",
            top_diagnosis="Melanoma" if mal else "Benign nevus",
            confidence_pct=82.0 if mal else 24.0,
            biopsy_recommended=bool(mal),
            rationale="Standardized mock frontier VLM zero-shot evaluation rationale.",
        )
        (case_dir / f"{StudyArm.ARM2_FRONTIER_VLM.value}.json").write_text(
            arm2.model_dump_json(indent=2), encoding="utf-8"
        )

        conformal = ConformalResult(
            stratum_key=f"{mod.value.upper()}|NON_ACRAL_CUTANEOUS",
            prediction_set=["malignant"] if mal else ["benign"],
            triage_action=(
                TriageAction.HIGH_RISK_BIOPSY_RECOMMENDED
                if mal
                else TriageAction.LOW_RISK_MONITOR
            ),
            q_hat_malignant=0.82,
            q_hat_benign=0.25,
            alpha_fn=0.05,
            alpha_fp=0.15,
            n_cal_malignant=40,
            n_cal_benign=90,
            small_sample_clamped=False,
        )
        (case_dir / f"{StudyArm.ARM3_CONFORMAL_ONLY.value}.json").write_text(
            conformal.model_dump_json(indent=2), encoding="utf-8"
        )

        arm4 = AnalyzeResponse(
            backbone_id=BackboneId.DERMFM_ZERO,
            modality=mod,
            anatomical_site=site,
            anatomical_domain=dom,
            fst_stratum=fst,
            p_mal=0.81 if mal else 0.19,
            qc=QCGateResult(status=QCStatus.PASS, mask_area_ratio=0.32, sigma_roi_sq=95.0, q_art=0.05),
            concepts=ConceptChecklistResult(
                checklist_used=(
                    ChecklistUsed.NONE_CLINICAL_ONLY
                    if mod == Modality.CLINICAL
                    else (ChecklistUsed.BRAAFF if dom == AnatomicalDomain.ACRAL_GLABROUS else ChecklistUsed.DERM7PT)
                ),
                concepts=[],
            ),
            conformal=conformal,
            retrieval=RetrievalResult(
                support_status=RetrievalSupportStatus.INSUFFICIENT_MATCHING_REFERENCE,
                fst_filter_applied=False,
                cutoff_used=0.35,
                neighbors=[],
            ),
            triage_action=conformal.triage_action,
        )
        (case_dir / f"{StudyArm.ARM4_FULL_SYSTEM.value}.json").write_text(
            arm4.model_dump_json(indent=2), encoding="utf-8"
        )

    (cache_dir / "master_pool.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    return db_path, cache_dir


def _sample_assessment(suspicion: float = 65.0) -> dict[str, object]:
    return ClinicianAssessment(
        malignancy_suspicion_pct=suspicion,
        biopsy_recommended=suspicion >= 50.0,
        top_differential="Melanocytic neoplasm",
        confidence_rating=4,
    ).model_dump(mode="json")


def _enroll_for_arm(client: TestClient, target_arm: StudyArm, prefix: str) -> dict[str, object]:
    for idx in range(16):
        resp = client.post(
            "/api/study/start",
            json={
                "participant_code": f"{prefix}_{idx}",
                "clinician_tier": ClinicianTier.DERMATOLOGIST.value,
                "years_experience": 8,
                "uses_dermoscopy": True,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        if data["assigned_arm"] == target_arm.value:
            return data
    raise AssertionError(f"Stratified block randomization did not yield {target_arm.value} in 16 enrollments.")


def test_reveal_ai_before_submit_initial_returns_403(tmp_path: Path):
    db_path, cache_dir = _build_synthetic_study_env(tmp_path)
    configure_study_paths(db_path=db_path, cache_dir=cache_dir)
    client = TestClient(app)

    session = _enroll_for_arm(client, StudyArm.ARM4_FULL_SYSTEM, "p403")
    sid = session["session_id"]

    case_resp = client.get("/api/study/next_case", params={"session_id": sid})
    assert case_resp.status_code == 200
    cid = case_resp.json()["case_id"]

    reveal_resp = client.get("/api/study/reveal_ai", params={"session_id": sid, "case_id": cid})
    assert reveal_resp.status_code == 403

    # Also verify submit_final before reveal_ai returns 403 even after submit_initial
    assert (
        client.post(
            "/api/study/submit_initial",
            json={"session_id": sid, "case_id": cid, "assessment": _sample_assessment(55.0)},
        ).status_code
        == 200
    )
    final_early = client.post(
        "/api/study/submit_final",
        json={"session_id": sid, "case_id": cid, "assessment": _sample_assessment(60.0)},
    )
    assert final_early.status_code == 403


def test_duplicate_submit_initial_returns_409(tmp_path: Path):
    db_path, cache_dir = _build_synthetic_study_env(tmp_path)
    configure_study_paths(db_path=db_path, cache_dir=cache_dir)
    client = TestClient(app)

    session = _enroll_for_arm(client, StudyArm.ARM3_CONFORMAL_ONLY, "p409")
    sid = session["session_id"]
    cid = client.get("/api/study/next_case", params={"session_id": sid}).json()["case_id"]

    first = client.post(
        "/api/study/submit_initial",
        json={"session_id": sid, "case_id": cid, "assessment": _sample_assessment(70.0)},
    )
    assert first.status_code == 200
    assert first.json()["auto_completed"] is False

    dup = client.post(
        "/api/study/submit_initial",
        json={"session_id": sid, "case_id": cid, "assessment": _sample_assessment(20.0)},
    )
    assert dup.status_code == 409


def test_arm1_unaided_auto_completes_on_submit_initial_and_forbids_reveal(tmp_path: Path):
    db_path, cache_dir = _build_synthetic_study_env(tmp_path)
    configure_study_paths(db_path=db_path, cache_dir=cache_dir)
    client = TestClient(app)

    session = _enroll_for_arm(client, StudyArm.ARM1_UNAIDED, "parm1")
    sid = session["session_id"]

    case0 = client.get("/api/study/next_case", params={"session_id": sid}).json()
    cid0 = case0["case_id"]
    assert case0["seq_idx"] == 0

    sub = client.post(
        "/api/study/submit_initial",
        json={"session_id": sid, "case_id": cid0, "assessment": _sample_assessment(42.0)},
    )
    assert sub.status_code == 200
    sub_data = sub.json()
    assert sub_data["assigned_arm"] == StudyArm.ARM1_UNAIDED.value
    assert sub_data["auto_completed"] is True
    assert sub_data["next_ready"] is True

    # SQLite stored final_json == initial_json atomically
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT initial_json, final_json, initial_submitted_at, final_submitted_at "
            "FROM trial_responses WHERE session_id = ? AND case_id = ?",
            (sid, cid0),
        ).fetchone()
    assert row is not None
    assert row[0] == row[1] and row[2] == row[3]

    # Arm 1 forbids reveal_ai
    rev = client.get("/api/study/reveal_ai", params={"session_id": sid, "case_id": cid0})
    assert rev.status_code == 403

    # One-click advance immediately yields seq_idx == 1
    case1 = client.get("/api/study/next_case", params={"session_id": sid}).json()
    assert case1["seq_idx"] == 1
    assert case1["case_id"] != cid0


def test_between_subject_arm_lock_across_entire_session_and_balanced_blocks(tmp_path: Path):
    # 1. Verify 120 master cases split into 3 balanced blocks of 40 cases
    cases_120 = [
        {
            "case_id": f"M_{i:03d}",
            "malignancy_binary": int(i % 4 == 0),
            "fst_stratum": FSTStratum.FST_IV_VI.value if i % 3 == 0 else FSTStratum.FST_I_III.value,
            "anatomical_domain": (
                AnatomicalDomain.ACRAL_GLABROUS.value
                if i % 10 == 0
                else AnatomicalDomain.NON_ACRAL_CUTANEOUS.value
            ),
            "modality": Modality.PAIRED.value if i % 2 == 0 else Modality.CLINICAL.value,
        }
        for i in range(120)
    ]
    blocks = partition_into_balanced_blocks(cases_120, n_blocks=3)
    assert len(blocks) == 3
    assert [len(b) for b in blocks] == [40, 40, 40]
    mal_counts = [sum(c["malignancy_binary"] for c in b) for b in blocks]
    assert max(mal_counts) - min(mal_counts) <= 1

    # 2. Walk entire AI session and confirm assigned_arm stays strictly locked
    db_path, cache_dir = _build_synthetic_study_env(tmp_path, n_cases=12)
    configure_study_paths(db_path=db_path, cache_dir=cache_dir)
    client = TestClient(app)

    session = _enroll_for_arm(client, StudyArm.ARM2_FRONTIER_VLM, "plock")
    sid = session["session_id"]
    total = session["total_cases"]
    assert total == 4

    seen_arms = set()
    for step in range(total):
        c = client.get("/api/study/next_case", params={"session_id": sid}).json()
        seen_arms.add(c["assigned_arm"])
        cid = c["case_id"]
        assert client.post(
            "/api/study/submit_initial",
            json={"session_id": sid, "case_id": cid, "assessment": _sample_assessment(30.0)},
        ).status_code == 200
        rev = client.get("/api/study/reveal_ai", params={"session_id": sid, "case_id": cid})
        assert rev.status_code == 200
        seen_arms.add(rev.json()["assigned_arm"])
        assert rev.json()["ai_payload"]["provider"] == "mock"
        fin = client.post(
            "/api/study/submit_final",
            json={"session_id": sid, "case_id": cid, "assessment": _sample_assessment(78.0)},
        )
        assert fin.status_code == 200
        assert fin.json()["study_completed"] is (step == total - 1)

    assert seen_arms == {StudyArm.ARM2_FRONTIER_VLM.value}


def test_precompute_study_cache_mock_vlm_and_paper_benchmarks(tmp_path: Path):
    cache_dir = tmp_path / "precomp_cache"
    records = [
        {
            "lesion_uid": f"milk::L{i}",
            "modality": Modality.PAIRED.value,
            "anatomical_site": AnatomicalSite.TORSO.value,
            "anatomical_domain": AnatomicalDomain.NON_ACRAL_CUTANEOUS.value,
            "fst_stratum": FSTStratum.UNKNOWN_FST.value,
            "malignancy_binary": int(i % 2 == 0),
            "p_mal": 0.85 if i % 2 == 0 else 0.15,
            "age": 55,
            "sex": "male",
            "derm_image_path": None,
            "clin_image_path": None,
            "split": "test",
            "biopsy_proven": True,
        }
        for i in range(6)
    ]
    precompute_study_cache(cases=records, cache_dir=cache_dir, vlm_provider="mock")
    assert (cache_dir / "master_pool.json").exists()
    arm2_raw = json.loads((cache_dir / "CASE_000" / "ARM2_FRONTIER_VLM.json").read_text())
    Arm2FrontierVLMPayload.model_validate(arm2_raw)
    arm4_raw = json.loads((cache_dir / "CASE_000" / "ARM4_FULL_SYSTEM.json").read_text())
    AnalyzeResponse.model_validate(arm4_raw)

    # Paper benchmark runner (TRIPOD+AI metrics + exclude_ham10000_overlap)
    df = pd.DataFrame(
        {
            "lesion_uid": [f"L{i}" for i in range(40)],
            "source_dataset": ["milk10k"] * 20 + ["ham10000"] * 10 + ["ddi"] * 10,
            "split": ["test"] * 40,
            "malignancy_binary": ([1, 0] * 20),
            "p_mal": [0.85 if i % 2 == 0 else 0.15 for i in range(40)],
        }
    )
    metrics = compute_tripod_metrics(df, backbone_id=BackboneId.DERMLIP_PANDERM, exclude_ham10000_overlap=True)
    assert metrics["n_eval"] == 30  # 10 HAM10000 rows excluded
    assert metrics["auroc"] > 0.95
    assert 0.0 <= metrics["brier"] <= 0.25
    assert 0.0 <= metrics["ece"] <= 0.30
    assert isinstance(metrics["dca_net_benefit_at_10pct"], float)


def test_export_predictions_pipeline_glue(tmp_path: Path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(6):
        img_path = img_dir / f"img_{i}.png"
        arr = np.random.default_rng(i + 10).integers(20, 235, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(img_path)
        sp = "train" if i < 4 else "test"
        rows.append(
            {
                "lesion_uid": f"milk10k::L_{i}",
                "patient_uid": f"PAT_{i}",
                "has_explicit_patient_id": True,
                "source_dataset": "milk10k",
                "modality": Modality.DERMOSCOPIC.value,
                "derm_image_path": str(img_path),
                "clin_image_path": None,
                "age": 50.0 + i,
                "sex": "female" if i % 2 == 0 else "male",
                "anatomical_site": AnatomicalSite.TORSO.value,
                "anatomical_domain": AnatomicalDomain.NON_ACRAL_CUTANEOUS.value,
                "fst_clinician": None,
                "milk_tone_inverted": i % 6,
                "biopsy_proven": True,
                "malignancy_binary": int(i % 2 == 0),
                "dx_11class": "mel" if i % 2 == 0 else "nv",
                "monet_json": None,
                "derm7pt_json": None,
                "braaff_json": None,
                "has_ruler_label": False,
                "split": sp,
            }
        )

    master_pq = tmp_path / "master_index.parquet"
    pd.DataFrame(rows).to_parquet(master_pq, index=False)

    pred_pq = tmp_path / "predictions_dinov2.parquet"
    export_predictions(
        master_parquet=master_pq,
        checkpoint_path=None,
        backbone_id=BackboneId.DINOV2_VITB14,
        output_parquet=pred_pq,
        batch_size=3,
        pretrained_backbone=False,
    )
    assert pred_pq.exists()
    pred_df = pd.read_parquet(pred_pq)
    assert "p_mal" in pred_df.columns and "z_joint" in pred_df.columns
    assert len(pred_df["z_joint"].iloc[0]) == 512

    cutoff = build_evidence_bank_from_parquet(
        embeddings_parquet=pred_pq,
        backbone_id=BackboneId.DINOV2_VITB14,
        bank_dir=tmp_path / "evidence_bank",
        cutoffs_path=tmp_path / "retrieval_cutoffs.json",
    )
    assert isinstance(cutoff, float)

    metrics = compute_tripod_metrics(pred_df, backbone_id=BackboneId.DINOV2_VITB14, n_bootstrap=10)
    assert metrics["n_eval"] == 2


def test_gemini_vlm_thinking_part_filter_and_429_retry_info(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests
    from scripts import precompute_study_cache as psc

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    sleeps: list[float] = []
    monkeypatch.setattr(psc.time, "sleep", lambda sec: sleeps.append(float(sec)))

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> dict:
            return self._payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise requests.HTTPError(f"HTTP {self.status_code}")

    calls: list[str] = []

    def _fake_post(url: str, json: dict, timeout: int) -> _FakeResp:
        calls.append(url)
        if len(calls) == 1:
            return _FakeResp(
                429,
                {
                    "error": {
                        "code": 429,
                        "message": "Rate limit exceeded",
                        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "12s"}],
                    }
                },
            )
        return _FakeResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "Considering differential diagnosis..."},
                                {
                                    "text": '{"top_diagnosis": "Melanoma", "confidence_pct": 88.5, "biopsy_recommended": true, "rationale": "Asymmetric variegated lesion suspicious for melanoma."}'
                                },
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(psc.requests, "post", _fake_post)

    res = psc._call_frontier_vlm(
        case={
            "age": 52,
            "sex": "female",
            "anatomical_site": "torso",
            "modality": "clinical",
            "clin_image_base64": "data:image/jpeg;base64,AAAA",
        },
        provider="gemini",
        gemini_model="gemini-3.8-flash",
    )
    assert len(calls) == 2
    assert "gemini-3.8-flash:generateContent" in calls[0]
    assert sleeps == [14.0]
    assert res.provider == "gemini"
    assert res.model_name == "gemini-3.8-flash"
    assert res.top_diagnosis == "Melanoma"
    assert res.confidence_pct == 88.5
    assert res.biopsy_recommended is True


def test_precompute_study_cache_vlm_only_resumes_and_preserves_arm4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import precompute_study_cache as psc

    cache_dir = tmp_path / "study_cache"
    cases = [
        {
            "case_id": f"CASE_{i:03d}",
            "lesion_uid": f"milk::R{i}",
            "modality": Modality.CLINICAL.value,
            "anatomical_site": AnatomicalSite.TORSO.value,
            "anatomical_domain": AnatomicalDomain.NON_ACRAL_CUTANEOUS.value,
            "fst_stratum": FSTStratum.FST_I_III.value,
            "malignancy_binary": int(i % 2),
            "p_mal": 0.72 if i % 2 else 0.14,
            "age": 48,
            "sex": "male",
            "clin_image_base64": "data:image/jpeg;base64,BBBB",
        }
        for i in range(3)
    ]
    psc.precompute_study_cache(cases=cases, cache_dir=cache_dir, vlm_provider="mock")
    arm4_before = (cache_dir / "CASE_001" / "ARM4_FULL_SYSTEM.json").read_text(encoding="utf-8")

    # Pre-populate CASE_000 with a real Gemini payload so vlm_only skips it cleanly
    cached_arm2 = Arm2FrontierVLMPayload(
        provider="gemini",
        model_name="gemini-3.8-flash",
        top_diagnosis="Cached nevus",
        confidence_pct=22.0,
        biopsy_recommended=False,
        rationale="Already queried from Gemini earlier and saved.",
    )
    (cache_dir / "CASE_000" / "ARM2_FRONTIER_VLM.json").write_text(
        cached_arm2.model_dump_json(indent=2), encoding="utf-8"
    )

    queried_ids: list[str] = []

    def _fake_vlm(case: dict, provider: str, gemini_model: str | None = None) -> Arm2FrontierVLMPayload:
        queried_ids.append(str(case["case_id"]))
        return Arm2FrontierVLMPayload(
            provider="gemini",
            model_name=gemini_model or "gemini-3.8-flash",
            top_diagnosis="Fresh carcinoma",
            confidence_pct=81.0,
            biopsy_recommended=True,
            rationale="Fresh Gemini VLM clinical evaluation saved incrementally.",
        )

    monkeypatch.setattr(psc, "_call_frontier_vlm", _fake_vlm)
    psc.precompute_study_cache(
        cases=cases,
        cache_dir=cache_dir,
        vlm_provider="gemini",
        vlm_only=True,
        min_interval_sec=0.0,
        gemini_model="gemini-3.8-flash",
    )

    assert queried_ids == ["CASE_001", "CASE_002"]
    assert json.loads((cache_dir / "CASE_000" / "ARM2_FRONTIER_VLM.json").read_text())["top_diagnosis"] == "Cached nevus"
    assert json.loads((cache_dir / "CASE_001" / "ARM2_FRONTIER_VLM.json").read_text())["provider"] == "gemini"
    assert (cache_dir / "CASE_001" / "ARM4_FULL_SYSTEM.json").read_text(encoding="utf-8") == arm4_before

    # Switching --gemini-model must not reuse stale responses from a different Gemini model
    queried_ids.clear()
    psc.precompute_study_cache(
        cases=cases,
        cache_dir=cache_dir,
        vlm_provider="gemini",
        vlm_only=True,
        min_interval_sec=0.0,
        gemini_model="gemini-3.5-flash",
    )
    assert queried_ids == ["CASE_000", "CASE_001", "CASE_002"]
    assert (
        json.loads((cache_dir / "CASE_000" / "ARM2_FRONTIER_VLM.json").read_text())["model_name"]
        == "gemini-3.5-flash"
    )
    assert (cache_dir / "CASE_001" / "ARM4_FULL_SYSTEM.json").read_text(encoding="utf-8") == arm4_before


def test_gemini_dual_key_rotation_and_equity_120_pool_balance(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import precompute_study_cache as psc
    from backend.services.study_store import partition_into_balanced_blocks

    monkeypatch.setenv("GEMINI_API_KEY", "primary-key-1")
    monkeypatch.setenv("GEMINI_API_KEY_FALLBACK", "fallback-key-2")
    monkeypatch.setattr(psc, "_ACTIVE_GEMINI_KEY_IDX", 0)
    monkeypatch.setattr(psc.time, "sleep", lambda _sec: None)

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> dict:
            return self._payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise AssertionError(f"Unexpected HTTP {self.status_code}")

    seen_urls: list[str] = []

    def _fake_post(url: str, json: dict, timeout: int) -> _FakeResp:
        seen_urls.append(url)
        if "key=primary-key-1" in url:
            return _FakeResp(
                429,
                {
                    "error": {
                        "code": 429,
                        "message": "Quota exceeded for RequestsPerDay",
                        "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}],
                    }
                },
            )
        return _FakeResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"top_diagnosis": "Melanoma", "confidence_pct": 91.0, "biopsy_recommended": true, "rationale": "Pigmented asymmetric lesion evaluated on fallback key."}'
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(psc.requests, "post", _fake_post)
    out = psc._call_frontier_vlm(
        case={
            "age": 60,
            "sex": "female",
            "anatomical_site": "sole",
            "modality": "clinical",
            "clin_image_base64": "data:image/jpeg;base64,AAAA",
        },
        provider="gemini",
        gemini_model="gemini-3.5-flash",
    )
    assert out.model_name == "gemini-3.5-flash"
    assert any("key=primary-key-1" in u for u in seen_urls)
    assert any("key=fallback-key-2" in u for u in seen_urls)

    # Multi-hour RetryInfo (>300s) without 'PerDay' text must also trigger daily rotation without sleeping 3600s
    seen_urls.clear()
    sleeps: list[float] = []
    monkeypatch.setattr(psc, "_ACTIVE_GEMINI_KEY_IDX", 0)
    monkeypatch.setattr(psc.time, "sleep", lambda sec: sleeps.append(float(sec)))

    def _fake_long_retry_post(url: str, json: dict, timeout: int) -> _FakeResp:
        seen_urls.append(url)
        if "key=primary-key-1" in url:
            return _FakeResp(
                429,
                {
                    "error": {
                        "code": 429,
                        "message": "Rate limit exceeded",
                        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "3600s"}],
                    }
                },
            )
        return _FakeResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"top_diagnosis": "Melanoma", "confidence_pct": 91.0, "biopsy_recommended": true, "rationale": "Pigmented asymmetric lesion evaluated on fallback key."}'
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(psc.requests, "post", _fake_long_retry_post)
    out2 = psc._call_frontier_vlm(
        case={
            "age": 60,
            "sex": "female",
            "anatomical_site": "sole",
            "modality": "clinical",
            "clin_image_base64": "data:image/jpeg;base64,AAAA",
        },
        provider="gemini",
        gemini_model="gemini-3-flash-preview",
    )
    assert out2.model_name == "gemini-3-flash-preview"
    assert max(sleeps) <= 90.0
    assert any("key=fallback-key-2" in u for u in seen_urls)

    # Equity 120-case pool & 3-block balance check
    rows = []
    for i in range(60):
        rows.append(
            {
                "lesion_uid": f"ddi::{i}",
                "source_dataset": "ddi",
                "modality": Modality.CLINICAL.value,
                "anatomical_domain": AnatomicalDomain.NON_ACRAL_CUTANEOUS.value,
                "fst_clinician": 5,
                "malignancy_binary": int(i % 2 == 0),
            }
        )
    for i in range(40):
        rows.append(
            {
                "lesion_uid": f"bald::{i}",
                "source_dataset": "bald",
                "modality": Modality.DERMOSCOPIC.value,
                "anatomical_domain": AnatomicalDomain.ACRAL_GLABROUS.value,
                "fst_clinician": None,
                "malignancy_binary": int(i % 2 == 0),
            }
        )
    for i in range(100):
        rows.append(
            {
                "lesion_uid": f"milk::{i}",
                "source_dataset": "milk10k",
                "modality": Modality.PAIRED.value,
                "anatomical_domain": AnatomicalDomain.NON_ACRAL_CUTANEOUS.value,
                "fst_clinician": 2 if i < 50 else None,
                "malignancy_binary": int(i % 2 == 0),
            }
        )
    sampled = psc._stratified_sample(pd.DataFrame(rows), pool_size=120, seed=42)
    assert len(sampled) == 120
    assert int((sampled["malignancy_binary"] == 1).sum()) == 60
    assert int((sampled["fst_stratum"] == FSTStratum.FST_IV_VI.value).sum()) >= 30
    assert int((sampled["anatomical_domain"] == AnatomicalDomain.ACRAL_GLABROUS.value).sum()) == 24

    records = [
        {**r, "case_id": f"CASE_{idx:03d}"} for idx, r in enumerate(sampled.to_dict(orient="records"))
    ]
    blocks = partition_into_balanced_blocks(records, n_blocks=3)
    for blk in blocks:
        assert len(blk) == 40
        assert sum(1 for c in blk if c["malignancy_binary"] == 1) == 20
        assert sum(1 for c in blk if c["fst_stratum"] == FSTStratum.FST_IV_VI.value) == 10
        assert sum(1 for c in blk if c["anatomical_domain"] == AnatomicalDomain.ACRAL_GLABROUS.value) == 8


def test_graceful_quota_stop_and_atomic_promote_and_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import precompute_study_cache as psc
    from scripts.compare_arm2_vs_arm4 import evaluate_arm2_vs_arm4

    live_dir = tmp_path / "study_cache"
    staging_dir = tmp_path / "study_cache_staging"
    cases = [
        {
            "case_id": "CASE_000",
            "lesion_uid": "ddi::1",
            "modality": Modality.CLINICAL.value,
            "anatomical_site": AnatomicalSite.TORSO.value,
            "anatomical_domain": AnatomicalDomain.NON_ACRAL_CUTANEOUS.value,
            "fst_stratum": FSTStratum.FST_IV_VI.value,
            "malignancy_binary": 1,
            "p_mal": 0.88,
            "age": 55,
            "sex": "female",
            "clin_image_base64": "data:image/jpeg;base64,AAAA",
        },
        {
            "case_id": "CASE_001",
            "lesion_uid": "bald::2",
            "modality": Modality.DERMOSCOPIC.value,
            "anatomical_site": AnatomicalSite.SOLE.value,
            "anatomical_domain": AnatomicalDomain.ACRAL_GLABROUS.value,
            "fst_stratum": FSTStratum.UNKNOWN_FST.value,
            "malignancy_binary": 0,
            "p_mal": 0.08,
            "age": 42,
            "sex": "male",
            "derm_image_base64": "data:image/jpeg;base64,BBBB",
        },
    ]
    psc.precompute_study_cache(cases=cases, cache_dir=live_dir, vlm_provider="mock")
    # Prepare uniform flash-lite live cache & identical staging master_pool
    staging_dir.mkdir(parents=True, exist_ok=True)
    (staging_dir / "master_pool.json").write_text(
        (live_dir / "master_pool.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    for cid, mal, bio in (("CASE_000", True, False), ("CASE_001", False, False)):
        lite_payload = Arm2FrontierVLMPayload(
            provider="gemini",
            model_name="gemini-3.5-flash-lite",
            top_diagnosis="Benign nevus" if not bio else "Melanoma",
            confidence_pct=70.0,
            biopsy_recommended=bio,
            rationale="Flash-lite baseline evaluation for paired benchmark test.",
        )
        (live_dir / cid / "ARM2_FRONTIER_VLM.json").write_text(
            lite_payload.model_dump_json(indent=2), encoding="utf-8"
        )
        (live_dir / cid / "ARM2_FLASH_LITE_SUPPLEMENTARY.json").write_text(
            lite_payload.model_dump_json(indent=2), encoding="utf-8"
        )

    # 1. --graceful-quota-stop saves CASE_000 and exits 0 cleanly on DailyQuotaExhaustedError at CASE_001
    calls = {"n": 0}

    def _fake_vlm(case: dict, provider: str, gemini_model: str | None = None) -> Arm2FrontierVLMPayload:
        calls["n"] += 1
        if calls["n"] == 2:
            raise psc.DailyQuotaExhaustedError("Simulated 20 RPD cap")
        return Arm2FrontierVLMPayload(
            provider="gemini",
            model_name=gemini_model or "gemini-3.5-flash",
            top_diagnosis="Melanoma",
            confidence_pct=86.0,
            biopsy_recommended=True,
            rationale="Flagship VLM melanoma assessment before quota stop.",
        )

    monkeypatch.setattr(psc, "_call_frontier_vlm", _fake_vlm)
    rc = psc.main(
        [
            "--cache-dir",
            str(staging_dir),
            "--vlm-only",
            "--vlm-provider",
            "gemini",
            "--gemini-model",
            "gemini-3.5-flash",
            "--min-interval-sec",
            "0.0",
            "--graceful-quota-stop",
        ]
    )
    assert rc == 0
    assert (staging_dir / "CASE_000" / "ARM2_FRONTIER_VLM.json").exists()
    assert not (staging_dir / "CASE_001" / "ARM2_FRONTIER_VLM.json").exists()

    # 2. promote_arm2_cache refuses incomplete cache and mixed-model cache
    with pytest.raises(ValueError, match="incomplete"):
        psc.promote_arm2_cache(staging_dir, live_dir, expected_model="gemini-3.5-flash")

    wrong_model = Arm2FrontierVLMPayload(
        provider="gemini",
        model_name="gemini-3-flash-preview",
        top_diagnosis="Acral nevus",
        confidence_pct=80.0,
        biopsy_recommended=False,
        rationale="Mismatched model payload that must fail atomic promotion.",
    )
    (staging_dir / "CASE_001").mkdir(parents=True, exist_ok=True)
    (staging_dir / "CASE_001" / "ARM2_FRONTIER_VLM.json").write_text(
        wrong_model.model_dump_json(indent=2), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Model mismatch"):
        psc.promote_arm2_cache(staging_dir, live_dir, expected_model="gemini-3.5-flash")

    # Live cache must remain untouched (still flash-lite)
    assert (
        json.loads((live_dir / "CASE_000" / "ARM2_FRONTIER_VLM.json").read_text())["model_name"]
        == "gemini-3.5-flash-lite"
    )

    # 3. compare_arm2_vs_arm4 computes exact paired metrics over matching flagship cases only
    report = evaluate_arm2_vs_arm4(
        study_cache_dir=live_dir,
        flagship_dir=staging_dir,
        flagship_model="gemini-3.5-flash",
    )
    assert report["n_pool"] == 2
    assert report["flagship_completed"] == 1
    assert report["flagship_remaining"] == 1
    assert report["paired_flagship"]["OVERALL"]["arm2_flagship"]["tp"] == 1
    assert report["paired_flagship"]["OVERALL"]["arm2_flagship"]["fn"] == 0
    assert report["paired_flagship"]["OVERALL"]["arm2_flash_lite"]["fn"] == 1
    assert report["paired_flagship"]["FST_IV_VI"]["n"] == 1

    # 4. Complete CASE_001 with matching flagship model -> atomic promote succeeds
    right_model = wrong_model.model_copy(update={"model_name": "gemini-3.5-flash"})
    (staging_dir / "CASE_001" / "ARM2_FRONTIER_VLM.json").write_text(
        right_model.model_dump_json(indent=2), encoding="utf-8"
    )
    promoted = psc.promote_arm2_cache(staging_dir, live_dir, expected_model="gemini-3.5-flash")
    assert promoted == 2
    assert (
        json.loads((live_dir / "CASE_001" / "ARM2_FRONTIER_VLM.json").read_text())["model_name"]
        == "gemini-3.5-flash"
    )

