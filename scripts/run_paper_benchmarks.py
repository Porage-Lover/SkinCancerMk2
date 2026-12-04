from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from backend.core.schemas import BackboneId


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def decision_curve_net_benefit(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.10
) -> float:
    """Decision Curve Analysis (DCA) net benefit at clinical risk threshold pt."""
    n = len(y_true)
    if n == 0 or threshold >= 1.0:
        return 0.0
    preds = y_prob >= threshold
    tp = float(np.sum((preds == 1) & (y_true == 1)))
    fp = float(np.sum((preds == 1) & (y_true == 0)))
    odds = threshold / (1.0 - threshold)
    return float((tp / n) - (fp / n) * odds)


def compute_tripod_metrics(
    df: pd.DataFrame,
    backbone_id: BackboneId,
    exclude_ham10000_overlap: bool = True,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, object]:
    """Compute TRIPOD+AI diagnostic performance, calibration, and DCA net benefit."""
    eval_df = df[df["split"] == "test"].copy()
    if backbone_id == BackboneId.DERMLIP_PANDERM and exclude_ham10000_overlap:
        eval_df = eval_df[~eval_df["source_dataset"].str.lower().isin({"ham10000"})].copy()

    y = eval_df["malignancy_binary"].to_numpy(dtype=np.int64)
    p = eval_df["p_mal"].to_numpy(dtype=np.float64)
    auroc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    brier = float(brier_score_loss(y, p))
    ece = compute_ece(y, p)
    nb_10 = decision_curve_net_benefit(y, p, threshold=0.10)

    rng = np.random.default_rng(seed)
    boot_aurocs: list[float] = []
    if len(y) > 4 and len(np.unique(y)) == 2:
        for _ in range(n_bootstrap):
            idx = rng.integers(0, len(y), size=len(y))
            if len(np.unique(y[idx])) == 2:
                boot_aurocs.append(float(roc_auc_score(y[idx], p[idx])))

    ci_lo = float(np.percentile(boot_aurocs, 2.5)) if boot_aurocs else auroc
    ci_hi = float(np.percentile(boot_aurocs, 97.5)) if boot_aurocs else auroc
    return {
        "backbone_id": backbone_id.value,
        "exclude_ham10000_overlap": exclude_ham10000_overlap,
        "n_eval": int(len(eval_df)),
        "auroc": auroc,
        "auroc_ci_low": ci_lo,
        "auroc_ci_high": ci_hi,
        "ece": ece,
        "brier": brier,
        "dca_net_benefit_at_10pct": nb_10,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate TRIPOD+AI benchmark tables.")
    parser.add_argument("--predictions-parquet", type=Path, required=True)
    parser.add_argument("--backbone", type=BackboneId, default=BackboneId.DERMFM_ZERO)
    parser.add_argument("--output-json", type=Path, default=Path("data/processed/tripod_benchmarks.json"))
    args = parser.parse_args(argv)

    df = pd.read_parquet(args.predictions_parquet)
    overall = compute_tripod_metrics(
        df, backbone_id=args.backbone, exclude_ham10000_overlap=True
    )
    by_dataset = {}
    for ds_name, sub_df in df[df["split"] == "test"].groupby("source_dataset"):
        by_dataset[str(ds_name)] = compute_tripod_metrics(
            sub_df, backbone_id=args.backbone, exclude_ham10000_overlap=False
        )

    report = {"overall": overall, "by_dataset": by_dataset}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
