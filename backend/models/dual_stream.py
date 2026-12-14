from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.core.schemas import (
    AnatomicalDomain,
    AnatomicalSite,
    DX11Class,
    MALIGNANT_11_CLASSES,
    Sex,
)

DX11_ORDER: tuple[DX11Class, ...] = tuple(DX11Class)
DX11_TO_INDEX: dict[DX11Class, int] = {cls: idx for idx, cls in enumerate(DX11_ORDER)}
MALIGNANT_11_INDICES: tuple[int, ...] = tuple(
    idx for idx, cls in enumerate(DX11_ORDER) if cls in MALIGNANT_11_CLASSES
)

SEX_TO_ID: dict[Sex, int] = {Sex.UNKNOWN: 0, Sex.MALE: 1, Sex.FEMALE: 2}
SITE_TO_ID: dict[AnatomicalSite, int] = {site: idx for idx, site in enumerate(AnatomicalSite)}
DOMAIN_TO_ID: dict[AnatomicalDomain, int] = {
    dom: idx for idx, dom in enumerate(AnatomicalDomain)
}


class DualViewFusionNet(nn.Module):
    """6-token Dual-View (Derm + Clinical) + 4-Token Tabular Fusion Transformer.

    Note: fst_clinician, fst_stratum, and milk_tone_inverted are strictly excluded
    from classifier inputs to prevent dataset-source shortcut learning.
    """

    def __init__(
        self,
        backbone_dim: int,
        hidden_dim: int = 512,
        modality_dropout_p: float = 0.35,
        tabular_dropout_p: float = 0.35,
        nhead: int = 8,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.backbone_dim = int(backbone_dim)
        self.hidden_dim = int(hidden_dim)
        self.modality_dropout_p = float(modality_dropout_p)
        self.tabular_dropout_p = float(tabular_dropout_p)

        self.derm_proj = nn.Sequential(
            nn.Linear(self.backbone_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.clin_proj = nn.Sequential(
            nn.Linear(self.backbone_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )

        self.e_derm = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        self.e_clin = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        nn.init.normal_(self.e_derm, std=0.02)
        nn.init.normal_(self.e_clin, std=0.02)

        # 4 Tabular FT-Transformer tokens ONLY: age, sex, anatomical_site, anatomical_domain
        self.age_tok = nn.Sequential(
            nn.Linear(2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.sex_emb = nn.Embedding(len(Sex) + 1, self.hidden_dim)
        self.site_emb = nn.Embedding(len(AnatomicalSite) + 1, self.hidden_dim)
        self.domain_emb = nn.Embedding(len(AnatomicalDomain) + 1, self.hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=nhead,
            dim_feedforward=self.hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )

        self.head_11class = nn.Linear(self.hidden_dim, len(DX11_ORDER))
        self.head_mal = nn.Linear(self.hidden_dim, 2)
        self.register_buffer("temperature", torch.ones(1, dtype=torch.float32))

    def apply_modality_dropout(self, modality_mask: torch.Tensor) -> torch.Tensor:
        """During training, randomly drop one image view on paired inputs with p=0.35."""
        if not self.training or self.modality_dropout_p <= 0.0:
            return modality_mask

        effective = modality_mask.clone()
        both_present = (effective[:, 0] > 0.5) & (effective[:, 1] > 0.5)
        if not torch.any(both_present):
            return effective

        probs = torch.rand(effective.shape[0], device=effective.device)
        drop_rows = both_present & (probs < self.modality_dropout_p)
        if torch.any(drop_rows):
            drop_derm = torch.rand(effective.shape[0], device=effective.device) < 0.5
            effective[drop_rows & drop_derm, 0] = 0.0
            effective[drop_rows & (~drop_derm), 1] = 0.0
        return effective

    def forward(
        self,
        derm_cls: Optional[torch.Tensor],
        clin_cls: Optional[torch.Tensor],
        modality_mask: torch.Tensor,
        age_norm: torch.Tensor,
        sex_id: torch.Tensor,
        site_id: torch.Tensor,
        domain_id: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size = modality_mask.shape[0]
        device = modality_mask.device

        if (modality_mask.sum(dim=1) < 0.5).any():
            raise ValueError("Every sample in modality_mask must keep >= 1 active view.")

        effective_mask = self.apply_modality_dropout(modality_mask.float())

        if derm_cls is None:
            derm_in = torch.zeros(batch_size, self.backbone_dim, device=device)
        else:
            derm_in = derm_cls

        if clin_cls is None:
            clin_in = torch.zeros(batch_size, self.backbone_dim, device=device)
        else:
            clin_in = clin_cls

        derm_tok = self.derm_proj(derm_in).unsqueeze(1) + self.e_derm
        clin_tok = self.clin_proj(clin_in).unsqueeze(1) + self.e_clin

        age_missing = torch.isnan(age_norm).float()
        age_clean = torch.nan_to_num(age_norm, nan=0.0).float()
        age_feat = torch.stack([age_clean, age_missing], dim=-1)
        tok_age = self.age_tok(age_feat).unsqueeze(1)
        tok_sex = self.sex_emb(sex_id.long()).unsqueeze(1)
        tok_site = self.site_emb(site_id.long()).unsqueeze(1)
        tok_dom = self.domain_emb(domain_id.long()).unsqueeze(1)

        tokens = torch.cat(
            [derm_tok, clin_tok, tok_age, tok_sex, tok_site, tok_dom], dim=1
        )  # [B, 6, hidden_dim]

        age_active = 1.0 - age_missing
        sex_active = (sex_id.long() != SEX_TO_ID[Sex.UNKNOWN]).to(effective_mask.dtype)
        site_known = (site_id.long() != SITE_TO_ID[AnatomicalSite.OTHER_CUTANEOUS]).to(effective_mask.dtype)
        dom_active = site_known
        tab_mask = torch.stack([age_active, sex_active, site_known, dom_active], dim=1).to(
            effective_mask.dtype
        )
        if self.training and self.tabular_dropout_p > 0.0:
            drop_all_tab = (torch.rand(batch_size, 1, device=device) < 0.25).to(effective_mask.dtype)
            keep_indiv = (torch.rand(batch_size, 4, device=device) >= self.tabular_dropout_p).to(
                effective_mask.dtype
            )
            tab_mask = tab_mask * (1.0 - drop_all_tab) * keep_indiv
        full_active = torch.cat([effective_mask, tab_mask], dim=1)  # [B, 6]
        src_key_padding_mask = full_active < 0.5

        encoded = self.encoder(tokens, src_key_padding_mask=src_key_padding_mask)

        # Masked mean-pooling strictly over unmasked active tokens
        active_weights = (~src_key_padding_mask).unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * active_weights).sum(dim=1) / active_weights.sum(dim=1).clamp_min(1.0)
        z_joint = F.normalize(pooled, p=2, dim=-1)

        logits_11class = self.head_11class(z_joint)
        logits_mal = self.head_mal(z_joint)
        return {
            "z_joint": z_joint,
            "logits_11class": logits_11class,
            "logits_mal": logits_mal,
        }

    def calibrated_malignancy_prob(self, logits_mal: torch.Tensor) -> torch.Tensor:
        temp = self.temperature.clamp_min(0.05)
        probs = torch.softmax(logits_mal / temp, dim=-1)
        return probs[:, 1]

    def fit_temperature(self, val_logits: torch.Tensor, val_labels: torch.Tensor) -> float:
        """Fit post-hoc Temperature Scaling T* on validation logits minimizing NLL."""
        logits_det = val_logits.detach().float()
        labels_det = val_labels.detach().long()
        log_t = nn.Parameter(torch.zeros(1, device=logits_det.device))
        optimizer = torch.optim.LBFGS([log_t], lr=0.05, max_iter=50)

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            t = torch.exp(log_t).clamp(0.05, 10.0)
            loss = F.cross_entropy(logits_det / t, labels_det)
            loss.backward()
            return loss

        optimizer.step(_closure)
        t_star = float(torch.exp(log_t).clamp(0.05, 10.0).item())
        with torch.no_grad():
            self.temperature.fill_(t_star)
        return t_star


def weighted_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    label_smoothing: float = 0.05,
    class_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    ce = F.cross_entropy(
        logits,
        targets,
        weight=class_weights,
        reduction="none",
        label_smoothing=label_smoothing,
    )
    pt = torch.exp(-ce)
    return (((1.0 - pt) ** gamma) * ce).mean()


def compute_dual_stream_loss(
    logits_mal: torch.Tensor,
    logits_11class: torch.Tensor,
    y_mal: torch.Tensor,
    y_11class: torch.Tensor,
    class_weights_11: Optional[torch.Tensor] = None,
    lambda_11: float = 0.5,
    lambda_consistency: float = 0.25,
) -> torch.Tensor:
    """Compute masked multi-task loss + hierarchical 11-class malignancy consistency."""
    loss_mal = F.cross_entropy(logits_mal, y_mal.long())

    valid_11 = y_11class >= 0
    if not torch.any(valid_11):
        return loss_mal

    sub_logits_11 = logits_11class[valid_11]
    sub_targets_11 = y_11class[valid_11].long()
    loss_11 = weighted_focal_loss(
        sub_logits_11,
        sub_targets_11,
        class_weights=class_weights_11,
    )

    p_mal = torch.softmax(logits_mal[valid_11], dim=-1)[:, 1].clamp(1e-6, 1.0 - 1e-6)
    p_11 = torch.softmax(sub_logits_11, dim=-1)
    p_mal_from_11 = p_11[:, list(MALIGNANT_11_INDICES)].sum(dim=-1).clamp(1e-6, 1.0 - 1e-6).detach()
    loss_consistency = F.binary_cross_entropy(p_mal, p_mal_from_11)

    return loss_mal + lambda_11 * loss_11 + lambda_consistency * loss_consistency
