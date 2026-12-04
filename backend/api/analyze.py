from __future__ import annotations

import base64
import io
from typing import Optional

import numpy as np
import torch
from fastapi import APIRouter
from PIL import Image

from backend.core.dependencies import get_registry
from backend.core.inference_lock import heavy_inference_lock
from backend.core.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    AnatomicalDomain,
    ChecklistUsed,
    ConceptChecklistResult,
    DX11Class,
    FSTStratum,
    Modality,
    QCGateResult,
    QCStatus,
    RetrievalResult,
    RetrievalSupportStatus,
    TriageAction,
    derive_anatomical_domain,
    derive_fst_stratum,
)
from backend.models.dual_stream import DOMAIN_TO_ID, DX11_ORDER, SEX_TO_ID, SITE_TO_ID
from backend.models.qc_artifact_gate import evaluate_qc_gate

router = APIRouter(prefix="/api", tags=["analyze"])


def _decode_base64_rgb(data_uri_or_b64: str) -> tuple[Image.Image, np.ndarray]:
    raw = data_uri_or_b64.strip()
    if "," in raw and raw.lower().startswith("data:"):
        raw = raw.split(",", 1)[1]
    img_bytes = base64.b64decode(raw)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return pil_img, np.asarray(pil_img, dtype=np.uint8)


def _empty_retrieval(cutoff: float = 0.0) -> RetrievalResult:
    return RetrievalResult(
        support_status=RetrievalSupportStatus.INSUFFICIENT_MATCHING_REFERENCE,
        fst_filter_applied=False,
        cutoff_used=cutoff,
        neighbors=[],
    )


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze_lesion(request: AnalyzeRequest) -> AnalyzeResponse:
    registry = get_registry()
    meta = request.metadata
    modality = request.modality or Modality.CLINICAL
    domain = meta.anatomical_domain or derive_anatomical_domain(meta.anatomical_site)
    fst_stratum = meta.fst_stratum or derive_fst_stratum(meta.fst_clinician)

    # 1. Immediate Out-Of-Scope Nail/Mucosal Short-Circuit
    if domain == AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL:
        return AnalyzeResponse(
            backbone_id=request.backbone_id,
            modality=modality,
            anatomical_site=meta.anatomical_site,
            anatomical_domain=domain,
            fst_stratum=fst_stratum,
            p_mal=None,
            predicted_11class=None,
            class_11_probs=None,
            qc=QCGateResult(
                status=QCStatus.PASS,
                mask_area_ratio=0.0,
                sigma_roi_sq=None,
                q_art=None,
                ruler_head_trained=False,
                flagged_artifacts=["out_of_scope_nail_mucosal"],
            ),
            concepts=ConceptChecklistResult(
                checklist_used=ChecklistUsed.NONE_OUT_OF_SCOPE,
                concepts=[],
            ),
            conformal=None,
            retrieval=_empty_retrieval(),
            triage_action=TriageAction.OUT_OF_SCOPE_SPECIALIST_REFERRAL,
        )

    derm_pil: Optional[Image.Image] = None
    derm_np: Optional[np.ndarray] = None
    clin_pil: Optional[Image.Image] = None
    clin_np: Optional[np.ndarray] = None

    if request.derm_image_base64 and request.derm_image_base64.strip():
        derm_pil, derm_np = _decode_base64_rgb(request.derm_image_base64)
    if request.clin_image_base64 and request.clin_image_base64.strip():
        clin_pil, clin_np = _decode_base64_rgb(request.clin_image_base64)

    primary_np = derm_np if derm_np is not None else clin_np
    assert primary_np is not None

    registry.load_backbone_bundle(request.backbone_id)
    assert registry.backbone is not None
    assert registry.fusion is not None
    assert registry.qc_mlp is not None
    assert registry.concepts is not None

    medsam_model = registry.ensure_medsam()
    precomputed_mask = registry.synthetic_test_mask(primary_np) if registry.test_mode else None

    with heavy_inference_lock, torch.no_grad():
        derm_cls = None
        clin_cls = None
        if derm_pil is not None:
            x_derm = registry.backbone.preprocess(derm_pil).unsqueeze(0).to(registry.device)
            derm_cls, _ = registry.backbone.encode_image(x_derm)
        if clin_pil is not None:
            x_clin = registry.backbone.preprocess(clin_pil).unsqueeze(0).to(registry.device)
            clin_cls, _ = registry.backbone.encode_image(x_clin)

        primary_emb = derm_cls if derm_cls is not None else clin_cls
        qc_result = evaluate_qc_gate(
            image_rgb=primary_np,
            modality=modality,
            medsam_model=medsam_model,
            qc_mlp=registry.qc_mlp,
            img_emb=primary_emb,
            precomputed_mask=precomputed_mask,
            include_overlay=True,
        )

        # 2. QC Short-Circuit if ROI is degenerate or severely blurred
        if qc_result.status == QCStatus.RETAKE_REQUIRED:
            short_checklist = (
                ChecklistUsed.NONE_CLINICAL_ONLY
                if modality == Modality.CLINICAL
                else (ChecklistUsed.BRAAFF if domain == AnatomicalDomain.ACRAL_GLABROUS else ChecklistUsed.DERM7PT)
            )
            return AnalyzeResponse(
                backbone_id=request.backbone_id,
                modality=modality,
                anatomical_site=meta.anatomical_site,
                anatomical_domain=domain,
                fst_stratum=fst_stratum,
                p_mal=None,
                predicted_11class=None,
                class_11_probs=None,
                qc=qc_result,
                concepts=ConceptChecklistResult(checklist_used=short_checklist, concepts=[]),
                conformal=None,
                retrieval=_empty_retrieval(),
                triage_action=TriageAction.RETAKE_REQUIRED,
            )

        # 3. 6-token DualViewFusionNet forward pass (strictly excludes FST)
        mod_mask = torch.tensor(
            [[1.0 if derm_cls is not None else 0.0, 1.0 if clin_cls is not None else 0.0]],
            dtype=torch.float32,
            device=registry.device,
        )
        age_norm_val = (meta.age - 50.0) / 25.0 if meta.age is not None else float("nan")
        out = registry.fusion(
            derm_cls=derm_cls,
            clin_cls=clin_cls,
            modality_mask=mod_mask,
            age_norm=torch.tensor([age_norm_val], dtype=torch.float32, device=registry.device),
            sex_id=torch.tensor([SEX_TO_ID[meta.sex]], dtype=torch.long, device=registry.device),
            site_id=torch.tensor([SITE_TO_ID[meta.anatomical_site]], dtype=torch.long, device=registry.device),
            domain_id=torch.tensor([DOMAIN_TO_ID[domain]], dtype=torch.long, device=registry.device),
        )

        p_mal = float(registry.fusion.calibrated_malignancy_prob(out["logits_mal"])[0].item())
        probs_11 = torch.softmax(out["logits_11class"], dim=-1)[0].cpu().tolist()
        class_11_probs = {cls: float(prob) for cls, prob in zip(DX11_ORDER, probs_11)}
        predicted_11 = DX11_ORDER[int(np.argmax(probs_11))]

        # 4. Dermoscopy-only Concept Checklists
        concept_res = registry.concepts.predict(
            derm_cls_feat=derm_cls,
            modality=modality,
            anatomical_domain=domain,
        )

        # 5. Modality-separated Mondrian Conformal Prediction
        conformal_res = registry.conformal.predict(
            p_mal=p_mal,
            modality=modality,
            anatomical_domain=domain,
            fst_stratum=fst_stratum,
        )

        # 6. Whitened FAISS Phenotype Retrieval
        if registry.retriever is not None:
            z_np = out["z_joint"][0].cpu().numpy().astype(np.float32)
            retrieval_res = registry.retriever.query(
                backbone_id=request.backbone_id,
                z_joint=z_np,
                modality=modality,
                anatomical_domain=domain,
                fst_stratum=fst_stratum,
            )
        else:
            retrieval_res = _empty_retrieval()

    return AnalyzeResponse(
        backbone_id=request.backbone_id,
        modality=modality,
        anatomical_site=meta.anatomical_site,
        anatomical_domain=domain,
        fst_stratum=fst_stratum,
        p_mal=p_mal,
        predicted_11class=predicted_11,
        class_11_probs=class_11_probs,
        qc=qc_result,
        concepts=concept_res,
        conformal=conformal_res,
        retrieval=retrieval_res,
        triage_action=conformal_res.triage_action,
    )
