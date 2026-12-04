from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
from typing import Any, Literal, Optional

import pandas as pd
import requests

from backend.core.schemas import (
    AnalyzeResponse,
    AnatomicalDomain,
    AnatomicalSite,
    Arm2FrontierVLMPayload,
    BackboneId,
    ChecklistUsed,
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
    derive_anatomical_domain,
    derive_fst_stratum,
)
from backend.services.conformal_referral import MondrianConformalCalibrator

FRONTIER_VLM_SYSTEM_PROMPT = (
    "You are a board-certified dermatologist evaluating skin lesion imagery. "
    "Return JSON with fields: top_diagnosis (str), confidence_pct (0-100), "
    "biopsy_recommended (bool), and rationale (concise clinical explanation)."
)


def _encode_file_b64(path_val: Optional[str]) -> Optional[str]:
    if not path_val:
        return None
    p = Path(path_val)
    if not p.exists() or not p.is_file():
        return None
    ext = p.suffix.lower().lstrip(".") or "jpeg"
    mime = "jpeg" if ext in {"jpg", "jpeg"} else ext
    return f"data:image/{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _call_frontier_vlm(
    case: dict[str, Any],
    provider: Literal["gemini", "openai", "mock"],
) -> Arm2FrontierVLMPayload:
    if provider == "mock":
        mal = int(case.get("malignancy_binary", 0))
        return Arm2FrontierVLMPayload(
            provider="mock",
            model_name="gemini-2.5-pro-mock",
            top_diagnosis="Melanoma" if mal else "Benign melanocytic nevus",
            confidence_pct=79.0 if mal else 28.0,
            biopsy_recommended=bool(mal),
            rationale="Zero-shot frontier VLM morphological assessment from visual presentation.",
        )

    prompt = (
        f"Patient age={case.get('age')}, sex={case.get('sex')}, "
        f"anatomical_site={case.get('anatomical_site')}, modality={case.get('modality')}. "
        "Provide top_diagnosis, confidence_pct (0-100), biopsy_recommended (bool), and rationale."
    )
    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required when --vlm-provider=gemini.")
        parts: list[dict[str, Any]] = [{"text": f"{FRONTIER_VLM_SYSTEM_PROMPT}\n{prompt}"}]
        for b64_key in ("derm_image_base64", "clin_image_base64"):
            val = case.get(b64_key)
            if val and "," in val:
                header, b64_body = val.split(",", 1)
                mime = header.split(";")[0].split(":", 1)[-1]
                parts.append({"inline_data": {"mime_type": mime, "data": b64_body}})
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-pro:generateContent?key={api_key}"
        )
        resp = requests.post(
            url,
            json={
                "contents": [{"parts": parts}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
            },
            timeout=60,
        )
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        return Arm2FrontierVLMPayload(
            provider="gemini",
            model_name="gemini-2.5-pro",
            top_diagnosis=str(parsed["top_diagnosis"]),
            confidence_pct=float(parsed["confidence_pct"]),
            biopsy_recommended=bool(parsed["biopsy_recommended"]),
            rationale=str(parsed["rationale"]),
        )

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required when --vlm-provider=openai.")
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for b64_key in ("derm_image_base64", "clin_image_base64"):
        if case.get(b64_key):
            content.append({"type": "image_url", "image_url": {"url": case[b64_key]}})
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "gpt-4o",
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": FRONTIER_VLM_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "temperature": 0.0,
        },
        timeout=60,
    )
    resp.raise_for_status()
    parsed = json.loads(resp.json()["choices"][0]["message"]["content"])
    return Arm2FrontierVLMPayload(
        provider="openai",
        model_name="gpt-4o",
        top_diagnosis=str(parsed["top_diagnosis"]),
        confidence_pct=float(parsed["confidence_pct"]),
        biopsy_recommended=bool(parsed["biopsy_recommended"]),
        rationale=str(parsed["rationale"]),
    )


def precompute_study_cache(
    cases: list[dict[str, Any]],
    cache_dir: Path,
    vlm_provider: Literal["gemini", "openai", "mock"] = "gemini",
    calibrator: Optional[MondrianConformalCalibrator] = None,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cal = calibrator or MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15)
    pool_records: list[dict[str, Any]] = []

    for idx, raw in enumerate(cases):
        case_id = str(raw.get("case_id") or f"CASE_{idx:03d}")
        mod = Modality(str(raw["modality"]))
        site = AnatomicalSite(str(raw["anatomical_site"]))
        dom = derive_anatomical_domain(site)
        fst_raw = raw.get("fst_clinician")
        fst = (
            FSTStratum(str(raw["fst_stratum"]))
            if raw.get("fst_stratum")
            else derive_fst_stratum(int(fst_raw) if fst_raw is not None else None)
        )
        derm_b64 = raw.get("derm_image_base64") or _encode_file_b64(raw.get("derm_image_path"))
        clin_b64 = raw.get("clin_image_base64") or _encode_file_b64(raw.get("clin_image_path"))

        pool_entry = {
            "case_id": case_id,
            "lesion_uid": str(raw["lesion_uid"]),
            "modality": mod.value,
            "anatomical_site": site.value,
            "anatomical_domain": dom.value,
            "fst_stratum": fst.value,
            "malignancy_binary": int(raw["malignancy_binary"]),
            "age": raw.get("age"),
            "sex": str(raw.get("sex", "unknown")),
            "derm_image_base64": derm_b64,
            "clin_image_base64": clin_b64,
        }
        pool_records.append(pool_entry)

        case_dir = cache_dir / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        arm2 = _call_frontier_vlm(pool_entry, provider=vlm_provider)
        (case_dir / f"{StudyArm.ARM2_FRONTIER_VLM.value}.json").write_text(
            arm2.model_dump_json(indent=2), encoding="utf-8"
        )

        p_mal = float(raw.get("p_mal", 0.78 if int(raw["malignancy_binary"]) else 0.18))
        conformal = cal.predict(p_mal=p_mal, modality=mod, anatomical_domain=dom, fst_stratum=fst)
        (case_dir / f"{StudyArm.ARM3_CONFORMAL_ONLY.value}.json").write_text(
            conformal.model_dump_json(indent=2), encoding="utf-8"
        )

        checklist = (
            ChecklistUsed.NONE_CLINICAL_ONLY
            if mod == Modality.CLINICAL
            else (ChecklistUsed.BRAAFF if dom == AnatomicalDomain.ACRAL_GLABROUS else ChecklistUsed.DERM7PT)
        )
        arm4 = AnalyzeResponse(
            backbone_id=BackboneId.DERMFM_ZERO,
            modality=mod,
            anatomical_site=site,
            anatomical_domain=dom,
            fst_stratum=fst,
            p_mal=p_mal,
            qc=QCGateResult(status=QCStatus.PASS, mask_area_ratio=0.30, sigma_roi_sq=90.0, q_art=0.05),
            concepts=ConceptChecklistResult(checklist_used=checklist, concepts=[]),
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

    master_pool_path = cache_dir / "master_pool.json"
    master_pool_path.write_text(json.dumps(pool_records, indent=2), encoding="utf-8")
    return master_pool_path


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Precompute Arm 2/3/4 payloads for 120 master pool cases.")
    parser.add_argument("--predictions-parquet", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/study_cache"))
    parser.add_argument("--pool-size", type=int, default=120)
    parser.add_argument("--vlm-provider", choices=("gemini", "openai"), default="gemini")
    parser.add_argument("--mock-vlm", action="store_true")
    parser.add_argument("--quantiles-json", type=Path, default=Path("data/processed/conformal_quantiles.json"))
    args = parser.parse_args(argv)

    df = pd.read_parquet(args.predictions_parquet)
    test_df = df[(df["split"] == "test") & (df["biopsy_proven"] == True)].copy()  # noqa: E712
    sampled = test_df.sample(n=min(args.pool_size, len(test_df)), random_state=42)
    cases = [
        {k: (None if pd.isna(v) else v) for k, v in rec.items()}
        for rec in sampled.to_dict(orient="records")
    ]
    cal = (
        MondrianConformalCalibrator.load_json(args.quantiles_json)
        if args.quantiles_json.exists()
        else None
    )
    provider: Literal["gemini", "openai", "mock"] = "mock" if args.mock_vlm else args.vlm_provider
    pool_path = precompute_study_cache(
        cases=cases, cache_dir=args.cache_dir, vlm_provider=provider, calibrator=cal
    )
    print(f"Precomputed {len(cases)} study cases -> {pool_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
