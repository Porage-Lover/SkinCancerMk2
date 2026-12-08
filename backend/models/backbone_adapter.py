from __future__ import annotations

import contextlib
import logging
import os
import sys
from pathlib import Path
from typing import Iterator, Optional

import timm
import torch
import torch.nn as nn
from PIL import Image
from dotenv import load_dotenv
from torchvision import transforms

from backend.core.schemas import BackboneId

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DERMFM_ZERO_SRC = PROJECT_ROOT / "third_party" / "DermFM-Zero" / "src"

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
PANDERM_MEAN = (0.5, 0.5, 0.5)
PANDERM_STD = (0.5, 0.5, 0.5)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@contextlib.contextmanager
def _isolated_dermfm_open_clip() -> Iterator[object]:
    """Import third_party/DermFM-Zero's bundled open_clip fork without poisoning upstream open_clip."""
    if not DERMFM_ZERO_SRC.exists():
        raise FileNotFoundError(
            f"Vendored DermFM-Zero source not found at {DERMFM_ZERO_SRC}. "
            "Clone https://github.com/SiyuanYan1/DermFM-Zero.git into third_party/DermFM-Zero."
        )

    src_str = str(DERMFM_ZERO_SRC)
    saved_modules = {
        name: mod
        for name, mod in list(sys.modules.items())
        if name == "open_clip" or name.startswith("open_clip.")
    }
    for name in saved_modules:
        sys.modules.pop(name, None)

    inserted = False
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
        inserted = True

    try:
        import open_clip as dermfm_open_clip

        yield dermfm_open_clip
    finally:
        if inserted and src_str in sys.path:
            sys.path.remove(src_str)
        for name in [
            k for k in list(sys.modules.keys()) if k == "open_clip" or k.startswith("open_clip.")
        ]:
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def _ensure_hf_token() -> None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        os.environ.setdefault("HF_TOKEN", token)


class BackboneAdapter(nn.Module):
    """Unified vision backbone wrapper for DermFM-Zero, DermLIP-PanDerm, and DINOv2."""

    def __init__(
        self,
        backbone_id: BackboneId = BackboneId.DERMFM_ZERO,
        pretrained: bool = True,
        image_size: int = 224,
        device: Optional[torch.device | str] = None,
    ) -> None:
        super().__init__()
        self.backbone_id = BackboneId(backbone_id)
        self.pretrained = pretrained
        self.image_size = int(image_size)
        if device is None:
            if torch.backends.mps.is_available():
                self.device_target = torch.device("mps")
            elif torch.cuda.is_available():
                self.device_target = torch.device("cuda")
            else:
                self.device_target = torch.device("cpu")
        else:
            self.device_target = torch.device(device)

        self._backend_kind: str = ""
        self.vision_model: nn.Module
        self.embed_dim: int
        self.lora_enabled: bool = False
        self.lora_r: int = 0
        self.lora_alpha: int = 0
        self.lora_target_modules: list[str] = []

        if self.backbone_id == BackboneId.DERMFM_ZERO:
            self._init_dermfm_zero(pretrained=pretrained)
            preprocess_cfg = getattr(self.vision_model, "preprocess_cfg", None) or {}
            default_mean = PANDERM_MEAN if pretrained else CLIP_MEAN
            default_std = PANDERM_STD if pretrained else CLIP_STD
            mean = tuple(float(v) for v in preprocess_cfg.get("mean", default_mean))
            std = tuple(float(v) for v in preprocess_cfg.get("std", default_std))
        elif self.backbone_id == BackboneId.DERMLIP_PANDERM:
            self._init_dermlip_panderm(pretrained=pretrained)
            preprocess_cfg = getattr(self.vision_model, "preprocess_cfg", None) or {}
            mean = tuple(float(v) for v in preprocess_cfg.get("mean", CLIP_MEAN))
            std = tuple(float(v) for v in preprocess_cfg.get("std", CLIP_STD))
        elif self.backbone_id == BackboneId.DINOV2_VITB14:
            self._init_dinov2(pretrained=pretrained)
            mean, std = IMAGENET_MEAN, IMAGENET_STD
        else:
            raise ValueError(f"Unsupported backbone_id: {self.backbone_id}")

        self._transform = transforms.Compose(
            [
                transforms.Resize(
                    (self.image_size, self.image_size),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        self.to(self.device_target)

    def _init_dermfm_zero(self, pretrained: bool) -> None:
        if pretrained:
            _ensure_hf_token()
            with _isolated_dermfm_open_clip() as fork_clip:
                clip_model, _, _ = fork_clip.create_model_and_transforms(  # type: ignore[attr-defined]
                    "hf-hub:redlessone/DermFM-Zero"
                )
        else:
            with _isolated_dermfm_open_clip() as fork_clip:
                clip_model, _, _ = fork_clip.create_model_and_transforms(  # type: ignore[attr-defined]
                    "ViT-L-16", pretrained=None
                )
        self.vision_model = clip_model.visual
        self._backend_kind = "open_clip"
        self.embed_dim = int(
            getattr(self.vision_model, "output_dim", None)
            or getattr(getattr(self.vision_model, "trunk", None), "num_classes", None)
            or 768
        )

    def _init_dermlip_panderm(self, pretrained: bool) -> None:
        import open_clip

        if pretrained:
            _ensure_hf_token()
            try:
                clip_model, _, _ = open_clip.create_model_and_transforms(
                    "hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256"
                )
            except Exception as exc:
                msg = str(exc).lower()
                if "403" in msg or "gated" in msg or "authorized" in msg or "forbidden" in msg:
                    raise
                with _isolated_dermfm_open_clip() as fork_clip:
                    clip_model, _, _ = fork_clip.create_model_and_transforms(  # type: ignore[attr-defined]
                        "hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256"
                    )
        else:
            clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained=None)
        self.vision_model = clip_model.visual
        self._backend_kind = "open_clip"
        self.embed_dim = int(
            getattr(self.vision_model, "output_dim", None)
            or getattr(getattr(self.vision_model, "trunk", None), "num_classes", None)
            or 512
        )

    def _init_dinov2(self, pretrained: bool) -> None:
        self.vision_model = timm.create_model(
            "vit_base_patch14_dinov2.lvd142m",
            pretrained=pretrained,
            num_classes=0,
            img_size=self.image_size,
        )
        self._backend_kind = "timm"
        self.embed_dim = int(getattr(self.vision_model, "num_features", 768))

    def preprocess(self, pil_img: Image.Image) -> torch.Tensor:
        """Resize to canonical square resolution and normalize for batched NaViT/ViT encoding."""
        return self._transform(pil_img.convert("RGB"))

    def encode_image(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cls_feat [B, D], patch_tokens [B, N, D]) with aligned feature dimension D."""
        if tensor.ndim != 4:
            raise ValueError(f"Expected 4D tensor [B, C, H, W], got shape {tuple(tensor.shape)}")

        if self._backend_kind == "timm":
            feats = self.vision_model.forward_features(tensor)  # type: ignore[operator]
            prefix = int(getattr(self.vision_model, "num_prefix_tokens", 1))
            cls_feat = feats[:, 0, :]
            patch_tokens = feats[:, prefix:, :]
            return cls_feat, patch_tokens

        visual = self.vision_model
        base_visual = visual.get_base_model() if hasattr(visual, "get_base_model") else visual
        if type(base_visual).__name__ == "PanDermVisualWrapper":
            out = visual(tensor)
            if isinstance(out, tuple) and len(out) == 2:
                return out
            return out, out.unsqueeze(1)

        if hasattr(visual, "output_tokens"):
            prev_flag = bool(visual.output_tokens)
            visual.output_tokens = True
            try:
                out = visual(tensor)
            finally:
                visual.output_tokens = prev_flag
            if isinstance(out, tuple) and len(out) == 2:
                pooled, tokens = out
                proj = getattr(visual, "proj", None)
                if proj is not None and tokens.shape[-1] != pooled.shape[-1]:
                    tokens = tokens @ proj
                return pooled, tokens

        if hasattr(visual, "trunk") and hasattr(visual.trunk, "forward_features"):
            feats = visual.trunk.forward_features(tensor)  # type: ignore[operator]
            if feats.ndim == 3:
                prefix = int(getattr(visual.trunk, "num_prefix_tokens", 1))
                pooled = visual.head(feats) if hasattr(visual, "head") else feats[:, 0, :]  # type: ignore[operator]
                tokens = feats[:, prefix:, :]
                return pooled, tokens

        pooled = visual(tensor)
        if isinstance(pooled, tuple) and len(pooled) == 2:
            return pooled
        return pooled, pooled.unsqueeze(1)

    def apply_lora(
        self,
        lora_r: int = 16,
        lora_alpha: Optional[int] = None,
        lora_dropout: float = 0.05,
        target_modules: Optional[list[str]] = None,
    ) -> list[str]:
        """Freeze base weights and attach PEFT LoRA adapters to backbone Linear layers."""
        if self.lora_enabled:
            return list(self.lora_target_modules)

        from peft import LoraConfig, get_peft_model

        for param in self.vision_model.parameters():
            param.requires_grad = False

        if target_modules is None:
            leaf_names = {
                name.split(".")[-1]
                for name, mod in self.vision_model.named_modules()
                if isinstance(mod, nn.Linear)
            }
            if "qkv" in leaf_names:
                resolved_targets = [m for m in ("qkv", "proj") if m in leaf_names]
            else:
                resolved_targets = [m for m in ("out_proj", "c_fc", "c_proj") if m in leaf_names]
        else:
            resolved_targets = list(target_modules)

        if not resolved_targets:
            raise ValueError(
                f"No matching LoRA target modules found on {type(self.vision_model).__name__}."
            )

        alpha = int(lora_alpha) if lora_alpha is not None else int(lora_r) * 2
        config = LoraConfig(
            r=int(lora_r),
            lora_alpha=alpha,
            target_modules=resolved_targets,
            lora_dropout=float(lora_dropout),
            bias="none",
        )
        self.vision_model = get_peft_model(self.vision_model, config).to(self.device_target)
        self.lora_enabled = True
        self.lora_r = int(lora_r)
        self.lora_alpha = alpha
        self.lora_target_modules = list(resolved_targets)
        return list(self.lora_target_modules)

    def extract_lora_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract only trainable LoRA adapter tensors (safe for redistribution)."""
        return {
            k: v.detach().cpu().clone()
            for k, v in self.vision_model.state_dict().items()
            if "lora_" in k
        }

    def load_lora_state_dict(
        self,
        lora_state_dict: dict[str, torch.Tensor],
        lora_r: int = 8,
        lora_alpha: Optional[int] = None,
        target_modules: Optional[list[str]] = None,
    ) -> None:
        """Attach matching PEFT LoRA modules and load saved LoRA adapter weights."""
        if not lora_state_dict:
            return
        was_training = self.training
        self.apply_lora(
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            target_modules=target_modules,
        )
        incompat = self.vision_model.load_state_dict(lora_state_dict, strict=False)
        missing_lora = [k for k in incompat.missing_keys if "lora_" in k]
        if incompat.unexpected_keys or missing_lora:
            raise RuntimeError(
                f"Failed to bind LoRA state_dict cleanly: unexpected={incompat.unexpected_keys}, "
                f"missing_lora={missing_lora}"
            )
        if not was_training:
            self.vision_model.eval()

    def forward(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_image(tensor)
