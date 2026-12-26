from __future__ import annotations

import gc
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from backend.core.inference_lock import heavy_inference_lock
from backend.core.schemas import BackboneId
from backend.models.backbone_adapter import BackboneAdapter
from backend.models.concept_head import ConceptRouter
from backend.models.dual_stream import DualViewFusionNet
from backend.models.qc_artifact_gate import QCArtifactMLP
from backend.services.conformal_referral import MondrianConformalCalibrator
from backend.services.phenotype_retrieval import PhenotypeRetriever
from backend.services.rag_scribe import GuidelineRetriever

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS_DIR = PROJECT_ROOT / "data" / "weights"
DEFAULT_QUANTILES_PATH = PROJECT_ROOT / "data" / "processed" / "conformal_quantiles.json"
DEFAULT_EVIDENCE_DIR = PROJECT_ROOT / "data" / "evidence_bank"
DEFAULT_CUTOFFS_PATH = PROJECT_ROOT / "data" / "processed" / "retrieval_cutoffs.json"


def resolve_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ModelRegistry:
    """Global singleton managing lazy-loaded backbones, MedSAM, conformal quantiles, FAISS, and RAG."""

    def __init__(self) -> None:
        self.device = resolve_device()
        self.test_mode: bool = os.environ.get("SKINCANCER_LIGHTWEIGHT_TEST_MODE") == "1"
        self.active_backbone_id: Optional[BackboneId] = None
        self.backbone: Optional[BackboneAdapter] = None
        self.fusion: Optional[DualViewFusionNet] = None
        self.qc_mlp: Optional[QCArtifactMLP] = None
        self.concepts: Optional[ConceptRouter] = None
        self.medsam: Optional[object] = None
        self.conformal: MondrianConformalCalibrator = MondrianConformalCalibrator()
        self.retriever: Optional[PhenotypeRetriever] = None
        self.guideline_retriever: GuidelineRetriever = GuidelineRetriever()

    def configure_for_testing(self) -> None:
        """Configure deterministic lightweight in-memory models for fast unit/API tests."""
        self.unload_all()
        self.test_mode = True
        self.device = torch.device("cpu")
        self.conformal = MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15)
        self.retriever = None

    def flush_memory(self) -> None:
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload_all(self) -> None:
        self.backbone = None
        self.fusion = None
        self.qc_mlp = None
        self.concepts = None
        self.medsam = None
        self.active_backbone_id = None
        self.flush_memory()

    def ensure_medsam(self) -> Optional[object]:
        if self.test_mode:
            return None
        if self.medsam is not None:
            return self.medsam
        ckpt = DEFAULT_WEIGHTS_DIR / "medsam_vit_b.pth"
        if not ckpt.exists():
            logger.warning("MedSAM checkpoint missing at %s", ckpt)
            return None
        try:
            from segment_anything import sam_model_registry

            model = sam_model_registry["vit_b"](checkpoint=str(ckpt))
            self.medsam = model.to(self.device).eval()
        except Exception as exc:
            logger.warning("Failed to load MedSAM: %s", exc)
            self.medsam = None
        return self.medsam

    def synthetic_test_mask(self, image_rgb: np.ndarray) -> np.ndarray:
        """Used strictly when test_mode=True (never in production, where MedSAM runs)."""
        h, w = image_rgb.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = h / 2.0, w / 2.0
        r = min(h, w) * 0.28
        return ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r**2)

    def load_backbone_bundle(self, backbone_id: BackboneId) -> None:
        """Load or hot-swap the active vision backbone + fusion/QC/concept heads under MPS guard."""
        if self.active_backbone_id == backbone_id and self.backbone is not None:
            return

        with heavy_inference_lock:
            if self.active_backbone_id == backbone_id and self.backbone is not None:
                return

            # Aggressively clear prior backbone to respect 24 GB M4 Pro unified memory
            self.backbone = None
            self.fusion = None
            self.qc_mlp = None
            self.concepts = None
            self.active_backbone_id = None
            self.flush_memory()

            if self.test_mode:
                adapter = BackboneAdapter(
                    backbone_id=backbone_id,
                    pretrained=False,
                    image_size=224,
                    device=self.device,
                ).eval()
                self.backbone = adapter
                self.fusion = DualViewFusionNet(backbone_dim=adapter.embed_dim).to(self.device).eval()
                self.qc_mlp = QCArtifactMLP(embed_dim=adapter.embed_dim).to(self.device).eval()
                self.concepts = ConceptRouter(embed_dim=adapter.embed_dim).to(self.device).eval()
                self.active_backbone_id = backbone_id
                return

            adapter = BackboneAdapter(
                backbone_id=backbone_id, pretrained=True, image_size=224, device=self.device
            ).eval()
            fusion = DualViewFusionNet(backbone_dim=adapter.embed_dim).to(self.device).eval()
            qc_mlp = QCArtifactMLP(embed_dim=adapter.embed_dim).to(self.device).eval()
            concepts = ConceptRouter(embed_dim=adapter.embed_dim).to(self.device).eval()

            ckpt_path = DEFAULT_WEIGHTS_DIR / f"v2_{backbone_id.value}.pt"
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                if "fusion_state_dict" in ckpt:
                    fusion.load_state_dict(ckpt["fusion_state_dict"], strict=True)
                if "qc_mlp_state_dict" in ckpt:
                    qc_mlp.load_state_dict(ckpt["qc_mlp_state_dict"], strict=True)
                retrained_monet_path = DEFAULT_WEIGHTS_DIR / f"qc_artifact_mlp_{backbone_id.value}_retrained.pt"
                if retrained_monet_path.exists():
                    monet_ckpt = torch.load(retrained_monet_path, map_location=self.device, weights_only=False)
                    if "qc_mlp_state_dict" in monet_ckpt:
                        qc_mlp.load_state_dict(monet_ckpt["qc_mlp_state_dict"], strict=True)
                if "concepts_state_dict" in ckpt:
                    concepts.load_state_dict(ckpt["concepts_state_dict"], strict=True)
                if "backbone_lora_state_dict" in ckpt and ckpt["backbone_lora_state_dict"]:
                    lora_r = int(ckpt.get("lora_r", 8))
                    lora_alpha = int(ckpt.get("lora_alpha", lora_r * 2))
                    lora_targets = ckpt.get("lora_target_modules")
                    adapter.load_lora_state_dict(
                        ckpt["backbone_lora_state_dict"],
                        lora_r=lora_r,
                        lora_alpha=lora_alpha,
                        target_modules=list(lora_targets) if lora_targets else None,
                    )
                    adapter.eval()
                if "temperature" in ckpt:
                    with torch.no_grad():
                        fusion.temperature.fill_(float(ckpt["temperature"]))
            else:
                logger.warning("Trained v2 checkpoint not found at %s; using freshly initialized heads.", ckpt_path)

            if DEFAULT_QUANTILES_PATH.exists():
                self.conformal = MondrianConformalCalibrator.load_json(DEFAULT_QUANTILES_PATH)
            if (DEFAULT_EVIDENCE_DIR / f"faiss_{backbone_id.value}.index").exists():
                self.retriever = PhenotypeRetriever(
                    bank_dir=DEFAULT_EVIDENCE_DIR, cutoffs_path=DEFAULT_CUTOFFS_PATH
                )

            self.backbone = adapter
            self.fusion = fusion
            self.qc_mlp = qc_mlp
            self.concepts = concepts
            self.active_backbone_id = backbone_id


_registry = ModelRegistry()


def get_registry() -> ModelRegistry:
    return _registry
