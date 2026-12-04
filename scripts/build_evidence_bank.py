from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from backend.core.schemas import BackboneId
from backend.services.phenotype_retrieval import build_evidence_bank_from_arrays


def build_evidence_bank_from_parquet(
    embeddings_parquet: Path,
    backbone_id: BackboneId,
    bank_dir: Path = Path("data/evidence_bank"),
    cutoffs_path: Path = Path("data/processed/retrieval_cutoffs.json"),
) -> float:
    df = pd.read_parquet(embeddings_parquet)
    biopsied = df[df["biopsy_proven"] == True].copy()  # noqa: E712
    train_df = biopsied[biopsied["split"] == "train"].copy()
    cal_df = biopsied[biopsied["split"] == "cal"].copy()
    if train_df.empty:
        raise ValueError("No biopsy_proven=True train rows found to build phenotype evidence bank.")

    def _meta_list(frame: pd.DataFrame) -> list[dict[str, object]]:
        records = []
        for _, row in frame.iterrows():
            dx = row.get("dx_11class")
            dx_label = str(dx) if pd.notna(dx) and str(dx) else ("malignant" if int(row["malignancy_binary"]) == 1 else "benign")
            records.append(
                {
                    "lesion_uid": str(row["lesion_uid"]),
                    "source_dataset": str(row["source_dataset"]),
                    "modality": str(row["modality"]),
                    "anatomical_domain": str(row["anatomical_domain"]),
                    "fst_clinician": int(row["fst_clinician"]) if pd.notna(row.get("fst_clinician")) else None,
                    "dx_label": dx_label,
                    "biopsy_proven": True,
                }
            )
        return records

    train_vecs = np.stack(train_df["z_joint"].tolist()).astype(np.float32)
    cal_vecs = (
        np.stack(cal_df["z_joint"].tolist()).astype(np.float32)
        if not cal_df.empty
        else np.zeros((0, train_vecs.shape[1]), dtype=np.float32)
    )
    return build_evidence_bank_from_arrays(
        backbone_id=backbone_id,
        train_vectors=train_vecs,
        train_metadata=_meta_list(train_df),
        cal_vectors=cal_vecs,
        cal_metadata=_meta_list(cal_df),
        bank_dir=bank_dir,
        cutoffs_path=cutoffs_path,
        whitening_dim=int(train_vecs.shape[1]),
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build whitened FAISS evidence bank and 10th-pct cutoffs.")
    parser.add_argument("--embeddings-parquet", type=Path, required=True)
    parser.add_argument("--backbone", type=BackboneId, default=BackboneId.DERMFM_ZERO)
    parser.add_argument("--bank-dir", type=Path, default=Path("data/evidence_bank"))
    parser.add_argument("--cutoffs-path", type=Path, default=Path("data/processed/retrieval_cutoffs.json"))
    args = parser.parse_args(argv)

    cutoff = build_evidence_bank_from_parquet(
        embeddings_parquet=args.embeddings_parquet,
        backbone_id=args.backbone,
        bank_dir=args.bank_dir,
        cutoffs_path=args.cutoffs_path,
    )
    print(f"Built FAISS evidence bank for {args.backbone.value}; 10th-pct cutoff={cutoff:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
