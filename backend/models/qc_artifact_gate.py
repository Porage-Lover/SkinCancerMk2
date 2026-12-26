from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.core.schemas import AnatomicalDomain, Modality, QCGateResult, QCStatus
from backend.models.medsam_xai import render_mask_overlay_base64, segment_lesion_medsam

MONET_ARTIFACT_NAMES: tuple[str, ...] = (
    "ulceration_crust",
    "hair",
    "vasculature_vessels",
    "erythema",
    "pigmentation",
    "gel_water_drop",
    "pen_ink",
    "ruler",
)

MONET_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "ulceration_crust": ("ulceration_crust",),
    "hair": ("hair",),
    "vasculature_vessels": ("vasculature_vessels",),
    "erythema": ("erythema",),
    "pigmentation": ("pigmentation",),
    "gel_water_drop": ("gel_water_drop", "gel_water_drop_fluid_dermoscopy_liquid"),
    "pen_ink": ("pen_ink", "skin_markings_pen_ink_purple_pen"),
    "ruler": ("ruler",),
}


def extract_monet_targets(parsed: dict[str, object]) -> tuple[np.ndarray, np.ndarray, float]:
    """Parse MONET JSON dict into (7-dim target, 7-dim valid mask, ruler float) using exact key aliases."""
    monet_target = np.zeros(7, dtype=np.float32)
    monet_mask = np.zeros(7, dtype=np.float32)
    for k_idx, k_name in enumerate(MONET_ARTIFACT_NAMES[:7]):
        for alias in MONET_KEY_ALIASES[k_name]:
            if alias in parsed and parsed[alias] is not None:
                monet_target[k_idx] = float(parsed[alias])
                monet_mask[k_idx] = 1.0
                break
    ruler_val = 0.0
    for alias in MONET_KEY_ALIASES["ruler"]:
        if alias in parsed and parsed[alias] is not None:
            ruler_val = float(parsed[alias])
            break
    return monet_target, monet_mask, ruler_val

# Validation-calibrated 5th-percentile ROI Laplacian variance thresholds (Tier-A val, n=869 valid ROIs)
DEFAULT_TAU_BLUR: dict[Modality, float] = {
    Modality.DERMOSCOPIC: 6.68,
    Modality.PAIRED: 6.68,
    Modality.CLINICAL: 11.06,
}
ACRAL_DERM_TAU_BLUR: float = 7.07


class QCArtifactMLP(nn.Module):
    """Predicts 7 MONET continuous attributes + p_ruler from concatenated [img_emb, modality_onehot]."""

    def __init__(self, embed_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(embed_dim) + 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, len(MONET_ARTIFACT_NAMES)),
        )
        self.register_buffer("ruler_head_trained", torch.tensor(False, dtype=torch.bool))

    def forward(self, img_emb: torch.Tensor, modality_onehot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([img_emb, modality_onehot.to(img_emb.dtype)], dim=-1)
        return self.net(x)

    def predict_probs(self, img_emb: torch.Tensor, modality_onehot: torch.Tensor) -> dict[str, float]:
        with torch.no_grad():
            probs = torch.sigmoid(self.forward(img_emb, modality_onehot))[0].cpu().tolist()
        return {name: float(val) for name, val in zip(MONET_ARTIFACT_NAMES, probs)}


def compute_qc_mlp_loss(
    logits: torch.Tensor,
    monet_targets: torch.Tensor,
    monet_mask: torch.Tensor,
    ruler_targets: torch.Tensor,
    has_ruler_label: torch.Tensor,
) -> torch.Tensor:
    """Compute BCE loss over MONET concepts + masked p_ruler (index 7)."""
    loss_monet = F.binary_cross_entropy_with_logits(
        logits[:, :7], monet_targets.float(), reduction="none"
    )
    monet_valid = monet_mask.float()
    total = (loss_monet * monet_valid).sum() / monet_valid.sum().clamp_min(1.0)

    ruler_valid = has_ruler_label.bool()
    if torch.any(ruler_valid):
        loss_ruler = F.binary_cross_entropy_with_logits(
            logits[ruler_valid, 7], ruler_targets[ruler_valid].float()
        )
        total = total + loss_ruler
    return total


def _dilate_lesion_mask(mask: np.ndarray) -> np.ndarray:
    area = float(mask.sum())
    if area <= 0.0:
        return mask.astype(np.uint8)
    equiv_radius = math.sqrt(area / math.pi)
    dilation_px = max(1, int(round(0.15 * equiv_radius)))
    ksize = 2 * dilation_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)


def compute_roi_blur_variance(image_rgb: np.ndarray, mask: np.ndarray) -> float:
    """Compute Laplacian variance strictly inside the 15%-dilated MedSAM lesion ROI."""
    dilated = _dilate_lesion_mask(mask)
    roi_pixels = dilated > 0
    if not np.any(roi_pixels):
        return float("nan")
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    vals = lap[roi_pixels]
    if vals.size == 0:
        return float("nan")
    return float(np.var(vals))


def modality_to_onehot(modality: Modality, device: Optional[torch.device] = None) -> torch.Tensor:
    mapping = {
        Modality.DERMOSCOPIC: [1.0, 0.0, 0.0],
        Modality.CLINICAL: [0.0, 1.0, 0.0],
        Modality.PAIRED: [0.0, 0.0, 1.0],
    }
    return torch.tensor([mapping[modality]], dtype=torch.float32, device=device)


def evaluate_qc_gate(
    image_rgb: np.ndarray,
    modality: Modality,
    medsam_model: Optional[object] = None,
    qc_mlp: Optional[QCArtifactMLP] = None,
    img_emb: Optional[torch.Tensor] = None,
    precomputed_mask: Optional[np.ndarray] = None,
    artifact_probs_override: Optional[dict[str, float]] = None,
    ruler_head_trained: Optional[bool] = None,
    tau_blur: Optional[dict[Modality, float]] = None,
    include_overlay: bool = False,
    anatomical_domain: Optional[AnatomicalDomain] = None,
) -> QCGateResult:
    """Run guarded MedSAM ROI QC + ROI-scoped blur + soft shortcut-artifact warning gate.

    Aligned with validation-calibrated non-blocking acquisition feedback:
      - Drops the uncalibrated upper area bound (>0.95) because close-up dermoscopy lesions
        routinely fill >95% of the frame (retains empty/tiny <0.005 guard).
      - Applies validation 5th-percentile blur cutoffs (6.68 non-acral derm/paired,
        7.07 acral derm/paired, 11.06 clinical).
      - Quarantines MONET shortcut warnings strictly to DERMOSCOPIC/PAIRED views.
    """
    if precomputed_mask is not None:
        mask = np.asarray(precomputed_mask, dtype=bool)
        mask_area_ratio = float(mask.sum()) / float(mask.size) if mask.size > 0 else 0.0
    else:
        mask, mask_area_ratio = segment_lesion_medsam(image_rgb, medsam_model)

    trained_ruler = (
        bool(ruler_head_trained)
        if ruler_head_trained is not None
        else (bool(qc_mlp.ruler_head_trained.item()) if qc_mlp is not None else False)
    )

    overlay_b64 = render_mask_overlay_base64(image_rgb, mask) if include_overlay else None

    # 1. Empty / tiny mask guard (upper >0.95 bound removed for close-up dermoscopy)
    if mask_area_ratio < 0.005:
        return QCGateResult(
            status=QCStatus.RETAKE_REQUIRED,
            mask_area_ratio=mask_area_ratio,
            sigma_roi_sq=None,
            q_art=None,
            ruler_head_trained=trained_ruler,
            flagged_artifacts=["invalid_lesion_roi"],
            mask_overlay_base64=overlay_b64,
        )

    # 2. ROI-scoped Laplacian blur check (15% dilated rim)
    thresholds = tau_blur or DEFAULT_TAU_BLUR
    blur_cutoff = (
        ACRAL_DERM_TAU_BLUR
        if (
            tau_blur is None
            and modality in (Modality.DERMOSCOPIC, Modality.PAIRED)
            and anatomical_domain == AnatomicalDomain.ACRAL_GLABROUS
        )
        else thresholds[modality]
    )
    sigma_roi_sq = compute_roi_blur_variance(image_rgb, mask)
    if not np.isfinite(sigma_roi_sq) or sigma_roi_sq < blur_cutoff:
        safe_sigma = sigma_roi_sq if np.isfinite(sigma_roi_sq) else 0.0
        return QCGateResult(
            status=QCStatus.RETAKE_REQUIRED,
            mask_area_ratio=mask_area_ratio,
            sigma_roi_sq=float(safe_sigma),
            q_art=None,
            ruler_head_trained=trained_ruler,
            flagged_artifacts=["severe_roi_blur"],
            mask_overlay_base64=overlay_b64,
        )

    # 3. Shortcut-artifact scoring (soft warnings only; quarantined strictly to DERMOSCOPIC/PAIRED
    #    because DDI-2 zero-shot clinical pen-ink AUROC collapsed to 0.5508 on smartphone photos).
    if artifact_probs_override is not None:
        probs = dict(artifact_probs_override)
    elif modality == Modality.CLINICAL:
        return QCGateResult(
            status=QCStatus.PASS,
            mask_area_ratio=mask_area_ratio,
            sigma_roi_sq=float(sigma_roi_sq),
            q_art=None,
            ruler_head_trained=trained_ruler,
            flagged_artifacts=[],
            mask_overlay_base64=overlay_b64,
        )
    elif qc_mlp is not None and img_emb is not None:
        onehot = modality_to_onehot(modality, device=img_emb.device)
        probs = qc_mlp.predict_probs(img_emb, onehot)
    else:
        probs = {"pen_ink": 0.0, "gel_water_drop": 0.0, "hair": 0.0, "ruler": 0.0}

    if modality in {Modality.DERMOSCOPIC, Modality.PAIRED}:
        candidates = {
            "pen_ink": float(probs.get("pen_ink", 0.0)),
            "gel_water_drop": float(probs.get("gel_water_drop", 0.0)),
            "hair": float(probs.get("hair", 0.0)),
        }
    else:
        candidates = {
            "pen_ink": float(probs.get("pen_ink", 0.0)),
            "hair": float(probs.get("hair", 0.0)),
        }
        if trained_ruler:
            candidates["ruler"] = float(probs.get("ruler", 0.0))

    q_art = max(candidates.values()) if candidates else 0.0
    flagged = [name for name, val in candidates.items() if val >= 0.45]
    status = QCStatus.SHORTCUT_ARTIFACT_WARNING if q_art >= 0.45 else QCStatus.PASS

    return QCGateResult(
        status=status,
        mask_area_ratio=mask_area_ratio,
        sigma_roi_sq=float(sigma_roi_sq),
        q_art=float(min(max(q_art, 0.0), 1.0)),
        ruler_head_trained=trained_ruler,
        flagged_artifacts=flagged,
        mask_overlay_base64=overlay_b64,
    )
