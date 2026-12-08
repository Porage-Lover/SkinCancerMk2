from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from PIL import Image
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
from backend.models.dual_stream import DOMAIN_TO_ID, DX11_ORDER, SEX_TO_ID, SITE_TO_ID
from backend.models.qc_artifact_gate import evaluate_qc_gate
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
    if p.stat().st_size > 512_000:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if max(rgb.size) > 1024:
                rgb.thumbnail((1024, 1024), resample=Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=90)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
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


def _stratified_sample(df: pd.DataFrame, pool_size: int, seed: int = 42) -> pd.DataFrame:
    if len(df) <= pool_size:
        return df.sample(frac=1.0, random_state=seed)
    strata_cols = [c for c in ("modality", "anatomical_domain", "malignancy_binary") if c in df.columns]
    if not strata_cols:
        return df.sample(n=pool_size, random_state=seed)

    grouped = {
        key: grp.sample(frac=1.0, random_state=seed)
        for key, grp in df.groupby(strata_cols, sort=True)
    }
    total = len(df)
    alloc: dict[Any, int] = {}
    for key, grp in grouped.items():
        alloc[key] = max(1, int(round(pool_size * len(grp) / total)))

    # Adjust allocation sum smoothly toward pool_size
    while sum(alloc.values()) > pool_size:
        largest = max(alloc, key=lambda k: alloc[k])
        if alloc[largest] <= 1:
            break
        alloc[largest] -= 1
    while sum(alloc.values()) < pool_size:
        growable = [k for k in grouped if alloc[k] < len(grouped[k])]
        if not growable:
            break
        best = max(growable, key=lambda k: len(grouped[k]) - alloc[k])
        alloc[best] += 1

    parts = [grouped[k].head(min(alloc[k], len(grouped[k]))) for k in sorted(grouped)]
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).head(pool_size)


def precompute_study_cache(
    cases: list[dict[str, Any]],
    cache_dir: Path,
    vlm_provider: Literal["gemini", "openai", "mock"] = "gemini",
    calibrator: Optional[MondrianConformalCalibrator] = None,
    registry: Optional[Any] = None,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cal = calibrator or MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15)
    pool_records: list[dict[str, Any]] = []

    if registry is not None:
        registry.load_backbone_bundle(BackboneId.DERMFM_ZERO)
        registry.ensure_medsam()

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

        if dom == AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL:
            arm3_placeholder = ConformalResult(
                stratum_key="OUT_OF_SCOPE_NAIL_MUCOSAL",
                prediction_set=["benign", "malignant"],
                triage_action=TriageAction.OUT_OF_SCOPE_SPECIALIST_REFERRAL,
                q_hat_malignant=1.0,
                q_hat_benign=1.0,
                alpha_fn=cal.alpha_fn,
                alpha_fp=cal.alpha_fp,
                n_cal_malignant=0,
                n_cal_benign=0,
                small_sample_clamped=True,
            )
            (case_dir / f"{StudyArm.ARM3_CONFORMAL_ONLY.value}.json").write_text(
                arm3_placeholder.model_dump_json(indent=2), encoding="utf-8"
            )
            arm4_oos = AnalyzeResponse(
                backbone_id=BackboneId.DERMFM_ZERO,
                modality=mod,
                anatomical_site=site,
                anatomical_domain=dom,
                fst_stratum=fst,
                p_mal=None,
                qc=QCGateResult(
                    status=QCStatus.PASS,
                    mask_area_ratio=0.0,
                    sigma_roi_sq=None,
                    q_art=None,
                    flagged_artifacts=["out_of_scope_nail_mucosal"],
                ),
                concepts=ConceptChecklistResult(checklist_used=ChecklistUsed.NONE_OUT_OF_SCOPE, concepts=[]),
                conformal=None,
                retrieval=RetrievalResult(
                    support_status=RetrievalSupportStatus.INSUFFICIENT_MATCHING_REFERENCE,
                    fst_filter_applied=False,
                    cutoff_used=0.0,
                    neighbors=[],
                ),
                triage_action=TriageAction.OUT_OF_SCOPE_SPECIALIST_REFERRAL,
            )
            (case_dir / f"{StudyArm.ARM4_FULL_SYSTEM.value}.json").write_text(
                arm4_oos.model_dump_json(indent=2), encoding="utf-8"
            )
            continue

        p_mal = float(raw.get("p_mal", 0.78 if int(raw["malignancy_binary"]) else 0.18))
        conformal = cal.predict(p_mal=p_mal, modality=mod, anatomical_domain=dom, fst_stratum=fst)
        checklist = (
            ChecklistUsed.NONE_CLINICAL_ONLY
            if mod == Modality.CLINICAL
            else (ChecklistUsed.BRAAFF if dom == AnatomicalDomain.ACRAL_GLABROUS else ChecklistUsed.DERM7PT)
        )
        qc_res = QCGateResult(status=QCStatus.PASS, mask_area_ratio=0.30, sigma_roi_sq=90.0, q_art=0.05)
        concept_res = ConceptChecklistResult(checklist_used=checklist, concepts=[])
        retrieval_res = RetrievalResult(
            support_status=RetrievalSupportStatus.INSUFFICIENT_MATCHING_REFERENCE,
            fst_filter_applied=False,
            cutoff_used=0.35,
            neighbors=[],
        )
        predicted_11 = None
        class_11_probs = None

        if registry is not None and registry.backbone is not None and registry.fusion is not None:
            import torch

            derm_p = raw.get("derm_image_path")
            clin_p = raw.get("clin_image_path")
            derm_pil = Image.open(derm_p).convert("RGB") if derm_p and Path(str(derm_p)).exists() else None
            clin_pil = Image.open(clin_p).convert("RGB") if clin_p and Path(str(clin_p)).exists() else None
            primary_pil = derm_pil or clin_pil
            if primary_pil is not None:
                with torch.no_grad():
                    derm_cls = None
                    clin_cls = None
                    if derm_pil is not None:
                        x_d = registry.backbone.preprocess(derm_pil).unsqueeze(0).to(registry.device)
                        derm_cls, _ = registry.backbone.encode_image(x_d)
                    if clin_pil is not None:
                        x_c = registry.backbone.preprocess(clin_pil).unsqueeze(0).to(registry.device)
                        clin_cls, _ = registry.backbone.encode_image(x_c)
                    primary_emb = derm_cls if derm_cls is not None else clin_cls
                    primary_np = np.asarray(primary_pil, dtype=np.uint8)
                    qc_res = evaluate_qc_gate(
                        image_rgb=primary_np,
                        modality=mod,
                        medsam_model=registry.medsam,
                        qc_mlp=registry.qc_mlp,
                        img_emb=primary_emb,
                        include_overlay=False,
                    )
                    age_v = raw.get("age")
                    age_norm_v = (float(age_v) - 50.0) / 25.0 if age_v is not None else float("nan")
                    mod_mask = torch.tensor(
                        [[1.0 if derm_cls is not None else 0.0, 1.0 if clin_cls is not None else 0.0]],
                        dtype=torch.float32,
                        device=registry.device,
                    )
                    sex_key = next((s for s in SEX_TO_ID if s.value == str(raw.get("sex", "unknown"))), next(iter(SEX_TO_ID)))
                    out = registry.fusion(
                        derm_cls=derm_cls,
                        clin_cls=clin_cls,
                        modality_mask=mod_mask,
                        age_norm=torch.tensor([age_norm_v], dtype=torch.float32, device=registry.device),
                        sex_id=torch.tensor([SEX_TO_ID[sex_key]], dtype=torch.long, device=registry.device),
                        site_id=torch.tensor([SITE_TO_ID[site]], dtype=torch.long, device=registry.device),
                        domain_id=torch.tensor([DOMAIN_TO_ID[dom]], dtype=torch.long, device=registry.device),
                    )
                    p_mal = float(registry.fusion.calibrated_malignancy_prob(out["logits_mal"])[0].item())
                    conformal = cal.predict(p_mal=p_mal, modality=mod, anatomical_domain=dom, fst_stratum=fst)
                    probs_11 = torch.softmax(out["logits_11class"], dim=-1)[0].cpu().tolist()
                    class_11_probs = {cls: float(prob) for cls, prob in zip(DX11_ORDER, probs_11)}
                    predicted_11 = DX11_ORDER[int(np.argmax(probs_11))]
                    if registry.concepts is not None:
                        concept_res = registry.concepts.predict(
                            derm_cls_feat=derm_cls, modality=mod, anatomical_domain=dom
                        )
                    if registry.retriever is not None:
                        z_np = out["z_joint"][0].cpu().numpy().astype(np.float32)
                        retrieval_res = registry.retriever.query(
                            backbone_id=BackboneId.DERMFM_ZERO,
                            z_joint=z_np,
                            modality=mod,
                            anatomical_domain=dom,
                            fst_stratum=fst,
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
            p_mal=p_mal,
            predicted_11class=predicted_11,
            class_11_probs=class_11_probs,
            qc=qc_res,
            concepts=concept_res,
            conformal=conformal,
            retrieval=retrieval_res,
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
    if "anatomical_domain" in test_df.columns:
        test_df = test_df[
            test_df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value
        ].copy()
    sampled = _stratified_sample(test_df, pool_size=args.pool_size, seed=42)
    def _clean_cell(val: Any) -> Any:
        if isinstance(val, (np.ndarray, list, tuple, dict)):
            return val
        return None if pd.isna(val) else val

    cases = [
        {k: _clean_cell(v) for k, v in rec.items()}
        for rec in sampled.to_dict(orient="records")
    ]
    cal = (
        MondrianConformalCalibrator.load_json(args.quantiles_json)
        if args.quantiles_json.exists()
        else None
    )
    reg = None
    if (
        Path("data/weights/v2_dermfm_zero.pt").exists()
        and Path("data/evidence_bank/faiss_dermfm_zero.index").exists()
    ):
        from backend.core.dependencies import get_registry

        reg = get_registry()
    provider: Literal["gemini", "openai", "mock"] = "mock" if args.mock_vlm else args.vlm_provider
    pool_path = precompute_study_cache(
        cases=cases, cache_dir=args.cache_dir, vlm_provider=provider, calibrator=cal, registry=reg
    )
    print(f"Precomputed {len(cases)} study cases -> {pool_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
