from __future__ import annotations

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from backend.core.schemas import (
    AnatomicalDomain,
    BackboneId,
    ChecklistUsed,
    Modality,
    QCStatus,
)
from backend.models.backbone_adapter import BackboneAdapter
from backend.models.concept_head import (
    BRAAFFHead,
    ConceptRouter,
    Derm7ptHead,
    PlattBootstrapCalibrator,
)
from backend.models.dual_stream import DualViewFusionNet, compute_dual_stream_loss
from backend.models.qc_artifact_gate import (
    MONET_ARTIFACT_NAMES,
    QCArtifactMLP,
    evaluate_qc_gate,
    extract_monet_targets,
)


def _dummy_pil(seed: int = 0, size: int = 224) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 220, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_sequential_dermfm_zero_and_dermlip_and_dinov2_same_process():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    img_a = _dummy_pil(seed=1)
    img_b = _dummy_pil(seed=2)

    fm_adapter = BackboneAdapter(
        BackboneId.DERMFM_ZERO, pretrained=False, image_size=224, device=device
    )
    batch_fm = torch.stack([fm_adapter.preprocess(img_a), fm_adapter.preprocess(img_b)], dim=0).to(device)
    cls_fm, patches_fm = fm_adapter.encode_image(batch_fm)
    assert cls_fm.shape == (2, fm_adapter.embed_dim)
    assert patches_fm.ndim == 3 and patches_fm.shape[0] == 2 and patches_fm.shape[2] == fm_adapter.embed_dim
    assert torch.isfinite(cls_fm).all()

    # Immediately load DermLIP-PanDerm in the exact same Python process (verify no open_clip fork collision)
    lip_adapter = BackboneAdapter(
        BackboneId.DERMLIP_PANDERM, pretrained=False, image_size=224, device=device
    )
    batch_lip = torch.stack([lip_adapter.preprocess(img_a), lip_adapter.preprocess(img_b)], dim=0).to(device)
    cls_lip, patches_lip = lip_adapter.encode_image(batch_lip)
    assert cls_lip.shape == (2, lip_adapter.embed_dim)
    assert patches_lip.ndim == 3 and patches_lip.shape[0] == 2 and patches_lip.shape[2] == lip_adapter.embed_dim

    # Also verify DINOv2 baseline in same process
    dino_adapter = BackboneAdapter(
        BackboneId.DINOV2_VITB14, pretrained=False, image_size=224, device=device
    )
    batch_dino = torch.stack([dino_adapter.preprocess(img_a), dino_adapter.preprocess(img_b)], dim=0).to(device)
    cls_dino, patches_dino = dino_adapter.encode_image(batch_dino)
    assert cls_dino.shape == (2, dino_adapter.embed_dim)
    assert patches_dino.ndim == 3 and patches_dino.shape[0] == 2 and patches_dino.shape[2] == dino_adapter.embed_dim


def test_qc_empty_and_degenerate_masks_short_circuit_and_soft_shortcut_warnings():
    sharp_rgb = np.random.default_rng(7).integers(20, 235, size=(256, 256, 3), dtype=np.uint8)

    # 1. All-zero MedSAM mask -> RETAKE_REQUIRED (never NaN -> PASS)
    empty_mask = np.zeros((256, 256), dtype=bool)
    res_empty = evaluate_qc_gate(
        image_rgb=sharp_rgb,
        modality=Modality.DERMOSCOPIC,
        medsam_model=None,
        precomputed_mask=empty_mask,
    )
    assert res_empty.status == QCStatus.RETAKE_REQUIRED
    assert "invalid_lesion_roi" in res_empty.flagged_artifacts

    # 2. Close-up full-frame mask (> 0.95) PASSES under validation-calibrated non-blocking QC
    #    (upper > 0.95 bound removed because close-up dermoscopy lesions routinely fill >95% of frame)
    full_mask = np.ones((256, 256), dtype=bool)
    res_full = evaluate_qc_gate(
        image_rgb=sharp_rgb,
        modality=Modality.CLINICAL,
        medsam_model=None,
        precomputed_mask=full_mask,
    )
    assert res_full.status == QCStatus.PASS
    assert "invalid_lesion_roi" not in res_full.flagged_artifacts

    # 3. MedSAM unavailable with no precomputed mask -> empty mask fallback -> RETAKE_REQUIRED (zero Otsu fallback)
    res_no_medsam = evaluate_qc_gate(
        image_rgb=sharp_rgb,
        modality=Modality.DERMOSCOPIC,
        medsam_model=None,
    )
    assert res_no_medsam.status == QCStatus.RETAKE_REQUIRED
    assert res_no_medsam.mask_area_ratio == 0.0

    # 4. Valid mask + sharp ROI + high shortcut artifact probs -> soft SHORTCUT_ARTIFACT_WARNING
    yy, xx = np.mgrid[0:256, 0:256]
    valid_mask = ((xx - 128) ** 2 + (yy - 128) ** 2) <= (50**2)
    res_warn = evaluate_qc_gate(
        image_rgb=sharp_rgb,
        modality=Modality.CLINICAL,
        medsam_model=None,
        precomputed_mask=valid_mask,
        artifact_probs_override={
            "pen_ink": 0.85,
            "hair": 0.10,
            "gel_water_drop": 0.05,
            "ruler": 0.95,
        },
        ruler_head_trained=False,
    )
    assert res_warn.status == QCStatus.SHORTCUT_ARTIFACT_WARNING
    assert "pen_ink" in res_warn.flagged_artifacts
    assert "ruler" not in res_warn.flagged_artifacts  # Masked when ruler_head_trained=False

    res_ruler = evaluate_qc_gate(
        image_rgb=sharp_rgb,
        modality=Modality.CLINICAL,
        medsam_model=None,
        precomputed_mask=valid_mask,
        artifact_probs_override={
            "pen_ink": 0.10,
            "hair": 0.10,
            "gel_water_drop": 0.05,
            "ruler": 0.92,
        },
        ruler_head_trained=True,
    )
    assert res_ruler.status == QCStatus.SHORTCUT_ARTIFACT_WARNING
    assert "ruler" in res_ruler.flagged_artifacts
    assert QCArtifactMLP(embed_dim=16)(torch.zeros(2, 16), torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])).shape == (2, 8)


def test_bald_blurred_margin_acral_image_passes_roi_blur_qc():
    size = 256
    yy, xx = np.mgrid[0:size, 0:size]
    lesion_mask = ((xx - 128) ** 2 + (yy - 128) ** 2) <= (45**2)

    # Sharp, high-frequency dermatoscopic texture inside the lesion
    rng = np.random.default_rng(123)
    sharp_img = rng.integers(10, 245, size=(size, size, 3), dtype=np.uint8)
    # Heavily privacy-blur the outer palmar/plantar background outside radius 55px
    blurred_bg = cv2.GaussianBlur(sharp_img, (51, 51), sigmaX=25.0)
    bg_mask = ((xx - 128) ** 2 + (yy - 128) ** 2) > (55**2)
    bald_like = sharp_img.copy()
    bald_like[bg_mask] = blurred_bg[bg_mask]

    res_bald = evaluate_qc_gate(
        image_rgb=bald_like,
        modality=Modality.DERMOSCOPIC,
        medsam_model=None,
        precomputed_mask=lesion_mask,
        artifact_probs_override={"pen_ink": 0.05, "hair": 0.05, "gel_water_drop": 0.10, "ruler": 0.0},
    )
    assert res_bald.status == QCStatus.PASS
    assert res_bald.sigma_roi_sq is not None and np.isfinite(res_bald.sigma_roi_sq)

    # Blurring the ENTIRE image (including ROI) must trigger RETAKE_REQUIRED
    fully_blurred = cv2.GaussianBlur(sharp_img, (51, 51), sigmaX=25.0)
    res_blur = evaluate_qc_gate(
        image_rgb=fully_blurred,
        modality=Modality.DERMOSCOPIC,
        medsam_model=None,
        precomputed_mask=lesion_mask,
    )
    assert res_blur.status == QCStatus.RETAKE_REQUIRED
    assert "severe_roi_blur" in res_blur.flagged_artifacts


def test_concept_router_dermoscopy_gating_and_platt_bootstrap_cis():
    embed_dim = 64
    router = ConceptRouter(embed_dim=embed_dim)
    feat = torch.randn(1, embed_dim)

    # 1. Clinical-only input short-circuits cleanly
    res_clin = router.predict(
        derm_cls_feat=None,
        modality=Modality.CLINICAL,
        anatomical_domain=AnatomicalDomain.NON_ACRAL_CUTANEOUS,
    )
    assert res_clin.checklist_used == ChecklistUsed.NONE_CLINICAL_ONLY
    assert res_clin.concepts == []

    # 2. Out-of-scope site short-circuits cleanly even with derm feature
    res_oos = router.predict(
        derm_cls_feat=feat,
        modality=Modality.DERMOSCOPIC,
        anatomical_domain=AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL,
    )
    assert res_oos.checklist_used == ChecklistUsed.NONE_OUT_OF_SCOPE
    assert res_oos.concepts == []

    # 3. Acral glabrous -> BRAAFFHead (6 features)
    res_acral = router.predict(
        derm_cls_feat=feat,
        modality=Modality.DERMOSCOPIC,
        anatomical_domain=AnatomicalDomain.ACRAL_GLABROUS,
    )
    assert res_acral.checklist_used == ChecklistUsed.BRAAFF
    assert len(res_acral.concepts) == 6
    expected_score = sum((c.weight or 0.0) * c.probability for c in res_acral.concepts)
    assert res_acral.braaff_expected_score == pytest.approx(expected_score, abs=1e-5)

    # 4. Non-acral paired -> Derm7ptHead (7 features)
    res_non_acral = router.predict(
        derm_cls_feat=feat,
        modality=Modality.PAIRED,
        anatomical_domain=AnatomicalDomain.NON_ACRAL_CUTANEOUS,
    )
    assert res_non_acral.checklist_used == ChecklistUsed.DERM7PT
    assert len(res_non_acral.concepts) == 7

    # 5. Offline 500-bootstrap Platt calibrator produces calibrated CIs bounding point prob
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, size=80)
    logits = (y * 2.2 - 1.1 + rng.normal(0, 0.5, size=80))[:, None]
    calibrator = PlattBootstrapCalibrator(num_concepts=1, n_bootstrap=500)
    calibrator.fit_oof_platt(logits, y[:, None], seed=42)
    p, lo, hi = calibrator.predict_with_ci(torch.tensor([[0.4]]))
    assert 0.0 <= float(lo[0, 0]) <= float(p[0, 0]) <= float(hi[0, 0]) <= 1.0
    assert isinstance(Derm7ptHead(embed_dim), torch.nn.Module)
    assert isinstance(BRAAFFHead(embed_dim), torch.nn.Module)


def test_dual_view_fusion_net_masked_pooling_modality_dropout_and_temperature():
    net = DualViewFusionNet(backbone_dim=64, hidden_dim=512, modality_dropout_p=0.35)

    # Strictly rejects fst_clinician / fst_stratum inputs (anti-shortcut rule)
    with pytest.raises(TypeError):
        net(
            derm_cls=torch.randn(2, 64),
            clin_cls=torch.randn(2, 64),
            modality_mask=torch.ones(2, 2),
            age_norm=torch.zeros(2),
            sex_id=torch.zeros(2, dtype=torch.long),
            site_id=torch.zeros(2, dtype=torch.long),
            domain_id=torch.zeros(2, dtype=torch.long),
            fst_clinician=torch.ones(2, dtype=torch.long),
        )

    batch_size = 8
    derm_cls = torch.randn(batch_size, 64)
    clin_cls = torch.randn(batch_size, 64)
    modality_mask = torch.tensor(
        [[1.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]] * 2, dtype=torch.float32
    )
    age_norm = torch.linspace(-1.0, 1.0, batch_size)
    sex_id = torch.zeros(batch_size, dtype=torch.long)
    site_id = torch.ones(batch_size, dtype=torch.long)
    domain_id = torch.zeros(batch_size, dtype=torch.long)

    # Train mode: modality dropout keeps >= 1 active view per sample
    net.train()
    torch.manual_seed(0)
    effective_mask = net.apply_modality_dropout(modality_mask)
    assert (effective_mask.sum(dim=1) >= 1.0).all()

    out = net(
        derm_cls=derm_cls,
        clin_cls=clin_cls,
        modality_mask=modality_mask,
        age_norm=age_norm,
        sex_id=sex_id,
        site_id=site_id,
        domain_id=domain_id,
    )
    assert out["z_joint"].shape == (batch_size, 512)
    norms = torch.linalg.norm(out["z_joint"], dim=-1)
    assert torch.allclose(norms, torch.ones(batch_size), atol=1e-4)
    assert out["logits_11class"].shape == (batch_size, 11)
    assert out["logits_mal"].shape == (batch_size, 2)

    # Mask dx_11class == -1 gracefully and compute consistency loss on valid 11-class rows
    y_mal = torch.tensor([1, 0, 1, 0, 1, 0, 0, 1], dtype=torch.long)
    y_11 = torch.tensor([4, 1, -1, -1, 0, -1, 1, 2], dtype=torch.long)
    loss = compute_dual_stream_loss(out["logits_mal"], out["logits_11class"], y_mal, y_11)
    assert torch.isfinite(loss) and float(loss.detach()) > 0.0

    # Fit post-hoc temperature T* on val logits
    net.eval()
    val_logits = torch.randn(40, 2)
    val_labels = torch.randint(0, 2, (40,))
    t_star = net.fit_temperature(val_logits, val_labels)
    assert t_star > 0.0
    p_mal = net.calibrated_malignancy_prob(out["logits_mal"])
    assert p_mal.shape == (batch_size,)
    assert ((p_mal >= 0.0) & (p_mal <= 1.0)).all()

    # Missing-metadata tokens (age=NaN, sex=unknown, site=other_cutaneous) must be masked without NaNs
    net.eval()
    out_missing = net(
        derm_cls=None,
        clin_cls=clin_cls[:2],
        modality_mask=torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float32),
        age_norm=torch.tensor([float("nan"), float("nan")], dtype=torch.float32),
        sex_id=torch.tensor([0, 0], dtype=torch.long),
        site_id=torch.tensor([0, 0], dtype=torch.long),
        domain_id=torch.tensor([0, 0], dtype=torch.long),
    )
    assert torch.isfinite(out_missing["z_joint"]).all()
    assert torch.isfinite(out_missing["logits_mal"]).all()


def test_monet_key_aliases_extract_milk10k_and_ddi2_extended_keys():
    milk_json = {
        "ulceration_crust": 0.1,
        "hair": 0.2,
        "vasculature_vessels": 0.3,
        "erythema": 0.4,
        "pigmentation": 0.5,
        "gel_water_drop_fluid_dermoscopy_liquid": 0.85,
        "skin_markings_pen_ink_purple_pen": 0.72,
    }
    target, mask, ruler = extract_monet_targets(milk_json)
    assert mask.shape == (7,)
    assert np.allclose(mask, np.ones(7))
    assert target[MONET_ARTIFACT_NAMES.index("gel_water_drop")] == pytest.approx(0.85)
    assert target[MONET_ARTIFACT_NAMES.index("pen_ink")] == pytest.approx(0.72)
    assert ruler == pytest.approx(0.0)

    ddi2_json = {"skin_markings_pen_ink_purple_pen": 0.9, "ruler": 1.0}
    t2, m2, r2 = extract_monet_targets(ddi2_json)
    assert float(m2.sum()) == 1.0
    assert m2[MONET_ARTIFACT_NAMES.index("pen_ink")] == pytest.approx(1.0)
    assert t2[MONET_ARTIFACT_NAMES.index("pen_ink")] == pytest.approx(0.9)
    assert r2 == pytest.approx(1.0)


def test_monet_qc_mlp_quarantined_to_dermoscopy_and_paired():
    sharp_rgb = np.random.default_rng(19).integers(20, 235, size=(256, 256, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:256, 0:256]
    valid_mask = ((xx - 128) ** 2 + (yy - 128) ** 2) <= (50**2)
    mlp = QCArtifactMLP(embed_dim=16).eval()
    # Bias all outputs high so any un-gated call triggers SHORTCUT_ARTIFACT_WARNING
    with torch.no_grad():
        for p in mlp.net[-1].parameters():
            p.fill_(5.0)
    emb = torch.zeros(1, 16)

    res_clin = evaluate_qc_gate(
        image_rgb=sharp_rgb,
        modality=Modality.CLINICAL,
        precomputed_mask=valid_mask,
        qc_mlp=mlp,
        img_emb=emb,
    )
    assert res_clin.status == QCStatus.PASS
    assert res_clin.q_art is None
    assert res_clin.flagged_artifacts == []

    res_derm = evaluate_qc_gate(
        image_rgb=sharp_rgb,
        modality=Modality.DERMOSCOPIC,
        precomputed_mask=valid_mask,
        qc_mlp=mlp,
        img_emb=emb,
    )
    assert res_derm.status == QCStatus.SHORTCUT_ARTIFACT_WARNING
    assert res_derm.q_art is not None and res_derm.q_art > 0.9
