from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from backend.core.schemas import (
    AnatomicalDomain,
    ChecklistUsed,
    ConceptChecklistResult,
    ConceptPrediction,
    Modality,
)

DERM7PT_NAMES: tuple[str, ...] = (
    "atypical_pigment_network",
    "blue_whitish_veil",
    "atypical_vascular_structures",
    "irregular_streaks",
    "irregular_dots_globules",
    "irregular_blotches",
    "regression_structures",
)

BRAAFF_SPEC: tuple[tuple[str, float], ...] = (
    ("irregular_blotch", 1.0),
    ("parallel_ridge_pattern", 3.0),
    ("asymmetry_structures", 1.0),
    ("asymmetry_colors", 1.0),
    ("parallel_furrow_pattern", -1.0),
    ("fibrillar_pattern", -1.0),
)


def _fit_1d_platt(logits: np.ndarray, targets: np.ndarray, l2_reg: float = 1e-2) -> tuple[float, float]:
    """Fit regularized 1D logistic regression P(y=1|z) = sigmoid(a*z + b) via Newton-Raphson."""
    if len(logits) == 0 or len(np.unique(targets)) < 2:
        return 1.0, 0.0

    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    a, b = 1.0, 0.0
    for _ in range(25):
        s = a * z + b
        s = np.clip(s, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-s))
        w = np.clip(p * (1.0 - p), 1e-6, None)
        g_a = float(np.sum((p - y) * z) + l2_reg * (a - 1.0))
        g_b = float(np.sum(p - y) + l2_reg * b)
        h_aa = float(np.sum(w * z * z) + l2_reg)
        h_ab = float(np.sum(w * z))
        h_bb = float(np.sum(w) + l2_reg)
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a -= da
        b -= db
        if abs(da) < 1e-6 and abs(db) < 1e-6:
            break
    return float(a), float(b)


class PlattBootstrapCalibrator(nn.Module):
    """Out-of-fold Platt Scaling with 500 offline bootstrapped calibrators for test-time 95% CIs."""

    def __init__(self, num_concepts: int, n_bootstrap: int = 500) -> None:
        super().__init__()
        self.num_concepts = int(num_concepts)
        self.n_bootstrap = int(n_bootstrap)
        self.register_buffer("point_a", torch.ones(self.num_concepts, dtype=torch.float32))
        self.register_buffer("point_b", torch.zeros(self.num_concepts, dtype=torch.float32))
        self.register_buffer(
            "boot_a", torch.ones(self.num_concepts, self.n_bootstrap, dtype=torch.float32)
        )
        self.register_buffer(
            "boot_b", torch.zeros(self.num_concepts, self.n_bootstrap, dtype=torch.float32)
        )
        self.register_buffer("calibrated", torch.tensor(False, dtype=torch.bool))

    def fit_oof_platt(
        self,
        oof_logits: np.ndarray,
        targets: np.ndarray,
        mask: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> None:
        logits_arr = np.asarray(oof_logits, dtype=np.float64)
        targets_arr = np.asarray(targets, dtype=np.float64)
        if logits_arr.shape[1] != self.num_concepts:
            raise ValueError("oof_logits column count does not match num_concepts.")

        rng = np.random.default_rng(seed)
        point_a = np.ones(self.num_concepts, dtype=np.float32)
        point_b = np.zeros(self.num_concepts, dtype=np.float32)
        boot_a = np.ones((self.num_concepts, self.n_bootstrap), dtype=np.float32)
        boot_b = np.zeros((self.num_concepts, self.n_bootstrap), dtype=np.float32)

        for k in range(self.num_concepts):
            valid = mask[:, k].astype(bool) if mask is not None else np.ones(len(logits_arr), dtype=bool)
            zk = logits_arr[valid, k]
            yk = targets_arr[valid, k]
            if len(zk) < 4 or len(np.unique(yk)) < 2:
                continue
            pa, pb = _fit_1d_platt(zk, yk)
            point_a[k] = pa
            point_b[k] = pb
            n_valid = len(zk)
            for m in range(self.n_bootstrap):
                idx = rng.integers(0, n_valid, size=n_valid)
                ba, bb = _fit_1d_platt(zk[idx], yk[idx])
                boot_a[k, m] = ba
                boot_b[k, m] = bb

        with torch.no_grad():
            self.point_a.copy_(torch.from_numpy(point_a).to(self.point_a.device))
            self.point_b.copy_(torch.from_numpy(point_b).to(self.point_b.device))
            self.boot_a.copy_(torch.from_numpy(boot_a).to(self.boot_a.device))
            self.boot_b.copy_(torch.from_numpy(boot_b).to(self.boot_b.device))
            self.calibrated.fill_(True)

    def predict_with_ci(
        self, logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (prob, ci_low, ci_high) of shape [B, K], clamping ci_low <= prob <= ci_high."""
        p = torch.sigmoid(logits * self.point_a.unsqueeze(0) + self.point_b.unsqueeze(0))
        if not bool(self.calibrated.item()):
            return p, p, p

        boot_logits = logits.unsqueeze(-1) * self.boot_a.unsqueeze(0) + self.boot_b.unsqueeze(0)
        boot_probs = torch.sigmoid(boot_logits)
        ci_low = torch.quantile(boot_probs, 0.025, dim=-1)
        ci_high = torch.quantile(boot_probs, 0.975, dim=-1)
        ci_low = torch.minimum(ci_low, p)
        ci_high = torch.maximum(ci_high, p)
        return p, ci_low, ci_high


class Derm7ptHead(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int = 256, n_bootstrap: int = 500) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(int(embed_dim), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, len(DERM7PT_NAMES)),
        )
        self.calibrator = PlattBootstrapCalibrator(len(DERM7PT_NAMES), n_bootstrap=n_bootstrap)

    def forward(self, derm_cls_feat: torch.Tensor) -> torch.Tensor:
        return self.mlp(derm_cls_feat)


class BRAAFFHead(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int = 256, n_bootstrap: int = 500) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(int(embed_dim), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, len(BRAAFF_SPEC)),
        )
        self.calibrator = PlattBootstrapCalibrator(len(BRAAFF_SPEC), n_bootstrap=n_bootstrap)

    def forward(self, derm_cls_feat: torch.Tensor) -> torch.Tensor:
        return self.mlp(derm_cls_feat)


class ConceptRouter(nn.Module):
    """Strict dermoscopy-only + domain-routed concept predictor."""

    def __init__(self, embed_dim: int, n_bootstrap: int = 500) -> None:
        super().__init__()
        self.derm7pt = Derm7ptHead(embed_dim=embed_dim, n_bootstrap=n_bootstrap)
        self.braaff = BRAAFFHead(embed_dim=embed_dim, n_bootstrap=n_bootstrap)

    @torch.no_grad()
    def predict(
        self,
        derm_cls_feat: Optional[torch.Tensor],
        modality: Modality,
        anatomical_domain: AnatomicalDomain,
    ) -> ConceptChecklistResult:
        if anatomical_domain == AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL:
            return ConceptChecklistResult(
                checklist_used=ChecklistUsed.NONE_OUT_OF_SCOPE,
                concepts=[],
                braaff_expected_score=None,
            )

        if modality == Modality.CLINICAL or derm_cls_feat is None:
            return ConceptChecklistResult(
                checklist_used=ChecklistUsed.NONE_CLINICAL_ONLY,
                concepts=[],
                braaff_expected_score=None,
            )

        if anatomical_domain == AnatomicalDomain.ACRAL_GLABROUS:
            logits = self.braaff(derm_cls_feat)
            p, lo, hi = self.braaff.calibrator.predict_with_ci(logits)
            concepts = [
                ConceptPrediction(
                    name=name,
                    probability=float(p[0, idx]),
                    ci_low=float(lo[0, idx]),
                    ci_high=float(hi[0, idx]),
                    weight=weight,
                )
                for idx, (name, weight) in enumerate(BRAAFF_SPEC)
            ]
            braaff_score = float(sum((c.weight or 0.0) * c.probability for c in concepts))
            return ConceptChecklistResult(
                checklist_used=ChecklistUsed.BRAAFF,
                concepts=concepts,
                braaff_expected_score=braaff_score,
            )

        logits = self.derm7pt(derm_cls_feat)
        p, lo, hi = self.derm7pt.calibrator.predict_with_ci(logits)
        concepts = [
            ConceptPrediction(
                name=name,
                probability=float(p[0, idx]),
                ci_low=float(lo[0, idx]),
                ci_high=float(hi[0, idx]),
                weight=None,
            )
            for idx, name in enumerate(DERM7PT_NAMES)
        ]
        return ConceptChecklistResult(
            checklist_used=ChecklistUsed.DERM7PT,
            concepts=concepts,
            braaff_expected_score=None,
        )
