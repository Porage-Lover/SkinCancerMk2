from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from backend.core.schemas import (
    AnatomicalDomain,
    ConformalResult,
    FSTStratum,
    Modality,
    TriageAction,
    build_conformal_stratum_key,
)


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> tuple[float, bool]:
    """Exact finite-sample conformal order statistic S_(k), k = ceil((n + 1) * (1 - alpha))."""
    n = int(len(scores))
    if n == 0:
        return 1.0, True
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return 1.0, True
    sorted_scores = np.sort(np.asarray(scores, dtype=np.float64))
    q_hat = float(sorted_scores[max(k - 1, 0)])
    return min(max(q_hat, 0.0), 1.0), False


class MondrianConformalCalibrator:
    """Modality-separated Label-Conditional Mondrian Conformal Prediction engine."""

    def __init__(
        self,
        alpha_fn: float = 0.05,
        alpha_fp: float = 0.15,
        fst_stratified_dermoscopy_enabled: bool = False,
    ) -> None:
        self.alpha_fn = float(alpha_fn)
        self.alpha_fp = float(alpha_fp)
        self.fst_stratified_dermoscopy_enabled = bool(fst_stratified_dermoscopy_enabled)
        self.quantiles: dict[str, dict[str, Any]] = {}

    def fit(
        self,
        p_mal: np.ndarray | Sequence[float],
        y_mal: np.ndarray | Sequence[int],
        modalities: Sequence[Modality],
        anatomical_domains: Sequence[AnatomicalDomain],
        fst_strata: Sequence[FSTStratum],
    ) -> dict[str, dict[str, Any]]:
        """Calibrate label-conditional quantiles strictly per stratum without majority shrinkage."""
        p_arr = np.asarray(p_mal, dtype=np.float64)
        y_arr = np.asarray(y_mal, dtype=np.int64)
        buckets: dict[str, list[int]] = {}
        for idx, (mod, dom, fst) in enumerate(zip(modalities, anatomical_domains, fst_strata)):
            if dom == AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL:
                continue
            key = build_conformal_stratum_key(
                modality=mod,
                anatomical_domain=dom,
                fst_stratum=fst,
                fst_stratified_dermoscopy_enabled=self.fst_stratified_dermoscopy_enabled,
            )
            buckets.setdefault(key, []).append(idx)

        quantiles: dict[str, dict[str, Any]] = {}
        for key, indices in sorted(buckets.items()):
            idx_arr = np.asarray(indices, dtype=np.int64)
            y_g = y_arr[idx_arr]
            p_g = p_arr[idx_arr]

            mal_scores = 1.0 - p_g[y_g == 1]
            ben_scores = p_g[y_g == 0]
            q_mal, clamped_mal = _finite_sample_quantile(mal_scores, self.alpha_fn)
            q_ben, clamped_ben = _finite_sample_quantile(ben_scores, self.alpha_fp)

            quantiles[key] = {
                "q_hat_malignant": q_mal,
                "q_hat_benign": q_ben,
                "n_cal_malignant": int(len(mal_scores)),
                "n_cal_benign": int(len(ben_scores)),
                "small_sample_clamped": bool(clamped_mal or clamped_ben),
                "mode": "split_conformal",
            }
        self.quantiles = quantiles
        return quantiles

    def fit_cross_conformal_cv_plus(
        self,
        p_mal: np.ndarray | Sequence[float],
        y_mal: np.ndarray | Sequence[int],
        patient_uids: Sequence[str],
        modalities: Sequence[Modality],
        anatomical_domains: Sequence[AnatomicalDomain],
        fst_strata: Sequence[FSTStratum],
        n_splits: int = 5,
        seed: int = 42,
        only_underpowered_below: Optional[int] = None,
    ) -> dict[str, dict[str, Any]]:
        """5-fold patient-grouped Cross-Conformal (CV+) quantile aggregation for rare strata."""
        p_arr = np.asarray(p_mal, dtype=np.float64)
        y_arr = np.asarray(y_mal, dtype=np.int64)
        buckets: dict[str, list[int]] = {}
        for idx, (mod, dom, fst) in enumerate(zip(modalities, anatomical_domains, fst_strata)):
            if dom == AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL:
                continue
            key = build_conformal_stratum_key(
                modality=mod,
                anatomical_domain=dom,
                fst_stratum=fst,
                fst_stratified_dermoscopy_enabled=self.fst_stratified_dermoscopy_enabled,
            )
            buckets.setdefault(key, []).append(idx)

        quantiles: dict[str, dict[str, Any]] = {}
        for key, indices in sorted(buckets.items()):
            idx_arr = np.asarray(indices, dtype=np.int64)
            y_g = y_arr[idx_arr]
            p_g = p_arr[idx_arr]
            groups_g = [patient_uids[i] for i in indices]

            n_groups = len(set(groups_g))
            k = min(n_splits, n_groups)
            _, y_cnt = np.unique(y_g, return_counts=True)
            if len(y_cnt) < 2 or k < 2 or int(y_cnt.min()) < k:
                q_mal, clamped_mal = _finite_sample_quantile(1.0 - p_g[y_g == 1], self.alpha_fn)
                q_ben, clamped_ben = _finite_sample_quantile(p_g[y_g == 0], self.alpha_fp)
            else:
                sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                fold_q_mal: list[float] = []
                fold_q_ben: list[float] = []
                clamped_flags: list[bool] = []
                for train_pos, _ in sgkf.split(idx_arr, y_g, groups_g):
                    y_fold = y_g[train_pos]
                    p_fold = p_g[train_pos]
                    qm, cm = _finite_sample_quantile(1.0 - p_fold[y_fold == 1], self.alpha_fn)
                    qb, cb = _finite_sample_quantile(p_fold[y_fold == 0], self.alpha_fp)
                    fold_q_mal.append(qm)
                    fold_q_ben.append(qb)
                    clamped_flags.append(cm or cb)
                q_mal = float(np.median(fold_q_mal))
                q_ben = float(np.median(fold_q_ben))
                clamped_mal = all(clamped_flags)
                clamped_ben = False

            entry = {
                "q_hat_malignant": q_mal,
                "q_hat_benign": q_ben,
                "n_cal_malignant": int((y_g == 1).sum()),
                "n_cal_benign": int((y_g == 0).sum()),
                "small_sample_clamped": bool(clamped_mal or clamped_ben),
                "mode": f"cv_plus_{k}fold",
            }
            if (
                only_underpowered_below is None
                or key not in self.quantiles
                or int(self.quantiles[key].get("n_cal_malignant", 0)) < only_underpowered_below
            ):
                quantiles[key] = entry
        self.quantiles.update(quantiles)
        return quantiles

    def predict(
        self,
        p_mal: float,
        modality: Modality,
        anatomical_domain: AnatomicalDomain,
        fst_stratum: FSTStratum,
    ) -> ConformalResult:
        stratum_key = build_conformal_stratum_key(
            modality=modality,
            anatomical_domain=anatomical_domain,
            fst_stratum=fst_stratum,
            fst_stratified_dermoscopy_enabled=self.fst_stratified_dermoscopy_enabled,
        )
        entry = self.quantiles.get(stratum_key)
        if entry is None:
            q_mal, q_ben = 1.0, 1.0
            n_mal, n_ben = 0, 0
            clamped = True
        else:
            q_mal = float(entry["q_hat_malignant"])
            q_ben = float(entry["q_hat_benign"])
            n_mal = int(entry["n_cal_malignant"])
            n_ben = int(entry["n_cal_benign"])
            clamped = bool(entry["small_sample_clamped"])

        prediction_set: list[Literal["benign", "malignant"]] = []
        if p_mal <= q_ben:
            prediction_set.append("benign")
        if (1.0 - p_mal) <= q_mal:
            prediction_set.append("malignant")

        if prediction_set == ["benign"]:
            action = TriageAction.LOW_RISK_MONITOR
        elif prediction_set == ["malignant"]:
            action = TriageAction.HIGH_RISK_BIOPSY_RECOMMENDED
        else:
            action = TriageAction.CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL

        return ConformalResult(
            stratum_key=stratum_key,
            prediction_set=prediction_set,
            triage_action=action,
            q_hat_malignant=q_mal,
            q_hat_benign=q_ben,
            alpha_fn=self.alpha_fn,
            alpha_fp=self.alpha_fp,
            n_cal_malignant=n_mal,
            n_cal_benign=n_ben,
            small_sample_clamped=clamped,
        )

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "alpha_fn": self.alpha_fn,
            "alpha_fp": self.alpha_fp,
            "fst_stratified_dermoscopy_enabled": self.fst_stratified_dermoscopy_enabled,
            "quantiles": self.quantiles,
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> MondrianConformalCalibrator:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cal = cls(
            alpha_fn=float(payload["alpha_fn"]),
            alpha_fp=float(payload["alpha_fp"]),
            fst_stratified_dermoscopy_enabled=bool(
                payload.get("fst_stratified_dermoscopy_enabled", False)
            ),
        )
        cal.quantiles = payload.get("quantiles", {})
        return cal
