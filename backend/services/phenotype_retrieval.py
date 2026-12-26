from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional, Sequence

import faiss
import numpy as np

from backend.core.schemas import (
    AnatomicalDomain,
    BackboneId,
    FSTStratum,
    Modality,
    PhenotypeNeighbor,
    RetrievalResult,
    RetrievalSupportStatus,
)

# macOS safety guard: prevent libomp.dylib duplicate-initialization aborts alongside PyTorch
faiss.omp_set_num_threads(1)


class WhiteningTransform:
    """Mean-centering + regularized ZCA whitening + L2 normalization."""

    def __init__(self, mu: np.ndarray, matrix: np.ndarray) -> None:
        self.mu = np.asarray(mu, dtype=np.float32)
        self.matrix = np.asarray(matrix, dtype=np.float32)

    @classmethod
    def fit(cls, vectors: np.ndarray, eps: float = 1e-2) -> WhiteningTransform:
        x = np.asarray(vectors, dtype=np.float64)
        mu = x.mean(axis=0)
        dim = x.shape[1]
        if x.shape[0] < 2:
            return cls(mu=mu.astype(np.float32), matrix=np.eye(dim, dtype=np.float32))
        centered = x - mu
        cov = np.cov(centered, rowvar=False) + eps * np.eye(dim, dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(cov)
        inv_sqrt = 1.0 / np.sqrt(np.clip(eigvals, eps, None))
        w = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
        return cls(mu=mu.astype(np.float32), matrix=w.astype(np.float32))

    def transform(self, vectors: np.ndarray) -> np.ndarray:
        x = np.asarray(vectors, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        whitened = (x - self.mu[None, :]) @ self.matrix.T
        norms = np.linalg.norm(whitened, axis=1, keepdims=True)
        normed = whitened / np.clip(norms, 1e-8, None)
        normed = np.ascontiguousarray(normed, dtype=np.float32)
        return normed[0] if single else normed

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mu=self.mu, matrix=self.matrix)

    @classmethod
    def load(cls, path: Path) -> WhiteningTransform:
        data = np.load(path)
        return cls(mu=data["mu"], matrix=data["matrix"])


def _init_meta_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS evidence_items (
            backbone_id TEXT NOT NULL,
            faiss_idx INTEGER NOT NULL,
            lesion_uid TEXT NOT NULL,
            source_dataset TEXT NOT NULL,
            modality TEXT NOT NULL,
            anatomical_domain TEXT NOT NULL,
            fst_clinician INTEGER,
            dx_label TEXT NOT NULL,
            biopsy_proven INTEGER NOT NULL,
            PRIMARY KEY (backbone_id, faiss_idx)
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_evidence_stratum
        ON evidence_items (backbone_id, modality, anatomical_domain, fst_clinician)
        """
    )
    conn.commit()


def _load_or_init_cutoffs(cutoffs_path: Path) -> dict[str, float]:
    if cutoffs_path.exists():
        return {k: float(v) for k, v in json.loads(cutoffs_path.read_text(encoding="utf-8")).items()}
    return {}


def build_evidence_bank_from_arrays(
    backbone_id: BackboneId,
    train_vectors: np.ndarray,
    train_metadata: Sequence[dict[str, Any]],
    cal_vectors: np.ndarray,
    cal_metadata: Sequence[dict[str, Any]],
    bank_dir: Path,
    cutoffs_path: Path,
    whitening_dim: int = 512,
) -> float:
    """Build whitened FAISS IndexFlatIP + SQLite metadata and calibrate 10th-pct top-3 cutoff."""
    faiss.omp_set_num_threads(1)
    if len(train_vectors) != len(train_metadata):
        raise ValueError("train_vectors and train_metadata length mismatch.")

    for row in train_metadata:
        if not bool(row.get("biopsy_proven", False)):
            raise ValueError("Only biopsy_proven=True items may enter the phenotype evidence bank.")

    bank_dir.mkdir(parents=True, exist_ok=True)
    whitener = WhiteningTransform.fit(train_vectors)
    whitener.save(bank_dir / f"whitening_{backbone_id.value}.npz")

    z_train_w = whitener.transform(train_vectors)
    dim = z_train_w.shape[1] if z_train_w.ndim == 2 else whitening_dim
    index = faiss.IndexFlatIP(dim)
    index.add(z_train_w)
    faiss.write_index(index, str(bank_dir / f"faiss_{backbone_id.value}.index"))

    db_path = bank_dir / "evidence_meta.sqlite"
    with sqlite3.connect(db_path) as conn:
        _init_meta_db(conn)
        conn.execute("DELETE FROM evidence_items WHERE backbone_id = ?", (backbone_id.value,))
        rows_to_insert = []
        for idx, meta in enumerate(train_metadata):
            fst_val = meta.get("fst_clinician")
            rows_to_insert.append(
                (
                    backbone_id.value,
                    idx,
                    str(meta["lesion_uid"]),
                    str(meta["source_dataset"]),
                    str(meta["modality"]),
                    str(meta["anatomical_domain"]),
                    int(fst_val) if fst_val is not None else None,
                    str(meta["dx_label"]),
                    1,
                )
            )
        conn.executemany(
            """
            INSERT INTO evidence_items (
                backbone_id, faiss_idx, lesion_uid, source_dataset, modality,
                anatomical_domain, fst_clinician, dx_label, biopsy_proven
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        conn.commit()

    # Calibrate empirical 10th percentile of mean within-stratum top-3 cosine similarity on cal
    retriever = PhenotypeRetriever(bank_dir=bank_dir, cutoffs_path=None)
    top3_means: list[float] = []
    if len(cal_vectors) > 0:
        for vec, meta in zip(cal_vectors, cal_metadata):
            if not bool(meta.get("biopsy_proven", False)):
                continue
            fst_raw = meta.get("fst_clinician")
            if fst_raw is None:
                fst = FSTStratum.UNKNOWN_FST
            elif int(fst_raw) <= 3:
                fst = FSTStratum.FST_I_III
            else:
                fst = FSTStratum.FST_IV_VI
            raw_sims = retriever._raw_top_k_similarities(
                backbone_id=backbone_id,
                z_joint=vec,
                modality=Modality(str(meta["modality"])),
                anatomical_domain=AnatomicalDomain(str(meta["anatomical_domain"])),
                fst_stratum=fst,
                k=3,
            )
            if len(raw_sims) == 3:
                top3_means.append(float(np.mean(raw_sims)))

    cutoff = float(np.percentile(top3_means, 10.0)) if top3_means else 0.0
    cutoffs = _load_or_init_cutoffs(cutoffs_path)
    cutoffs[backbone_id.value] = cutoff
    cutoffs_path.parent.mkdir(parents=True, exist_ok=True)
    cutoffs_path.write_text(json.dumps(cutoffs, indent=2, sort_keys=True), encoding="utf-8")
    return cutoff


MALIGNANT_DX_LABELS: frozenset[str] = frozenset({"mel", "bcc", "sccka", "akiec", "mal_oth"})


class PhenotypeRetriever:
    """Stratum-filtered whitened FAISS k-NN evidence retriever."""

    def __init__(
        self,
        bank_dir: Path = Path("data/evidence_bank"),
        cutoffs_path: Optional[Path] = Path("data/processed/retrieval_cutoffs.json"),
        min_stratum_malignant: int = 20,
    ) -> None:
        faiss.omp_set_num_threads(1)
        self.bank_dir = Path(bank_dir)
        self.cutoffs_path = cutoffs_path
        self.min_stratum_malignant = int(min_stratum_malignant)
        self._indexes: dict[str, faiss.Index] = {}
        self._whiteners: dict[str, WhiteningTransform] = {}
        self._cutoffs: dict[str, float] = (
            _load_or_init_cutoffs(cutoffs_path) if cutoffs_path is not None else {}
        )

    def _get_assets(self, backbone_id: BackboneId) -> tuple[faiss.Index, WhiteningTransform]:
        key = backbone_id.value
        if key not in self._indexes:
            faiss.omp_set_num_threads(1)
            idx_path = self.bank_dir / f"faiss_{key}.index"
            w_path = self.bank_dir / f"whitening_{key}.npz"
            if not idx_path.exists() or not w_path.exists():
                raise FileNotFoundError(f"Missing evidence bank files for backbone '{key}' in {self.bank_dir}.")
            self._indexes[key] = faiss.read_index(str(idx_path))
            self._whiteners[key] = WhiteningTransform.load(w_path)
        return self._indexes[key], self._whiteners[key]

    def _candidate_ids_for_stratum(
        self,
        backbone_id: BackboneId,
        modality: Modality,
        anatomical_domain: AnatomicalDomain,
        fst_stratum: FSTStratum,
    ) -> tuple[list[int], dict[int, dict[str, Any]], bool]:
        db_path = self.bank_dir / "evidence_meta.sqlite"
        if not db_path.exists():
            return [], {}, False

        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT faiss_idx, lesion_uid, source_dataset, modality, anatomical_domain,
                       fst_clinician, dx_label, biopsy_proven
                FROM evidence_items
                WHERE backbone_id = ? AND modality = ? AND anatomical_domain = ? AND biopsy_proven = 1
                """,
                (backbone_id.value, modality.value, anatomical_domain.value),
            ).fetchall()

        if not rows:
            return [], {}, False

        has_any_fst = any(row["fst_clinician"] is not None for row in rows)
        apply_fst = has_any_fst and fst_stratum != FSTStratum.UNKNOWN_FST

        meta_by_idx: dict[int, dict[str, Any]] = {}
        candidate_ids: list[int] = []
        for row in rows:
            fst_val = row["fst_clinician"]
            if apply_fst:
                if fst_val is None:
                    continue
                if fst_stratum == FSTStratum.FST_I_III and not (1 <= int(fst_val) <= 3):
                    continue
                if fst_stratum == FSTStratum.FST_IV_VI and not (4 <= int(fst_val) <= 6):
                    continue
            idx = int(row["faiss_idx"])
            candidate_ids.append(idx)
            meta_by_idx[idx] = dict(row)
        return candidate_ids, meta_by_idx, apply_fst

    def _raw_top_k_similarities(
        self,
        backbone_id: BackboneId,
        z_joint: np.ndarray,
        modality: Modality,
        anatomical_domain: AnatomicalDomain,
        fst_stratum: FSTStratum,
        k: int = 3,
    ) -> list[float]:
        candidate_ids, _, _ = self._candidate_ids_for_stratum(
            backbone_id, modality, anatomical_domain, fst_stratum
        )
        if not candidate_ids:
            return []
        index, whitener = self._get_assets(backbone_id)
        q_w = whitener.transform(np.asarray(z_joint, dtype=np.float32))[None, :]

        # Keep SWIG IDSelectorBatch and SearchParameters alive across index.search
        sel_ids = np.asarray(candidate_ids, dtype=np.int64)
        selector = faiss.IDSelectorBatch(sel_ids)
        params = faiss.SearchParameters(sel=selector)
        dists, ids = index.search(q_w, k, params=params)

        sims: list[float] = []
        for sim, idx in zip(dists[0].tolist(), ids[0].tolist()):
            if int(idx) == -1:
                continue
            sims.append(float(np.clip(sim, -1.0, 1.0)))
        return sims

    def query(
        self,
        backbone_id: BackboneId,
        z_joint: np.ndarray,
        modality: Modality,
        anatomical_domain: AnatomicalDomain,
        fst_stratum: FSTStratum,
        k: int = 3,
    ) -> RetrievalResult:
        cutoff = float(self._cutoffs.get(backbone_id.value, 0.0))
        candidate_ids, meta_by_idx, apply_fst = self._candidate_ids_for_stratum(
            backbone_id, modality, anatomical_domain, fst_stratum
        )
        n_mal_stratum = sum(
            1
            for m in meta_by_idx.values()
            if str(m.get("dx_label", "")).lower() in MALIGNANT_DX_LABELS
        )
        # Clinical safety quarantine: suppress neighbor panels when the matched training stratum
        # holds fewer than `min_stratum_malignant` biopsy-proven malignant anchors (e.g., CLINICAL|FST_IV_VI
        # has n_mal=15 < 20, where displaying k=3 neighbors produced 58.3% benign-majority panels on cancers).
        if len(candidate_ids) < k or (
            self.min_stratum_malignant > 0 and n_mal_stratum < self.min_stratum_malignant
        ):
            return RetrievalResult(
                support_status=RetrievalSupportStatus.INSUFFICIENT_MATCHING_REFERENCE,
                fst_filter_applied=apply_fst,
                cutoff_used=cutoff,
                neighbors=[],
            )

        index, whitener = self._get_assets(backbone_id)
        q_w = whitener.transform(np.asarray(z_joint, dtype=np.float32))[None, :]

        sel_ids = np.asarray(candidate_ids, dtype=np.int64)
        selector = faiss.IDSelectorBatch(sel_ids)
        params = faiss.SearchParameters(sel=selector)
        dists, ids = index.search(q_w, k, params=params)

        valid_pairs: list[tuple[int, float]] = []
        for sim, idx in zip(dists[0].tolist(), ids[0].tolist()):
            int_idx = int(idx)
            if int_idx == -1:
                continue
            valid_pairs.append((int_idx, float(np.clip(sim, -1.0, 1.0))))

        # Strip idx==-1 before counting valid neighbors; enforce calibrated mean top-k cutoff
        if len(valid_pairs) < k or float(np.mean([sim for _, sim in valid_pairs])) < cutoff:
            return RetrievalResult(
                support_status=RetrievalSupportStatus.INSUFFICIENT_MATCHING_REFERENCE,
                fst_filter_applied=apply_fst,
                cutoff_used=cutoff,
                neighbors=[],
            )

        neighbors: list[PhenotypeNeighbor] = []
        for int_idx, sim in valid_pairs:
            m = meta_by_idx[int_idx]
            neighbors.append(
                PhenotypeNeighbor(
                    lesion_uid=str(m["lesion_uid"]),
                    source_dataset=str(m["source_dataset"]),
                    modality=Modality(str(m["modality"])),
                    anatomical_domain=AnatomicalDomain(str(m["anatomical_domain"])),
                    fst_clinician=int(m["fst_clinician"]) if m["fst_clinician"] is not None else None,
                    dx_label=str(m["dx_label"]),
                    biopsy_proven=True,
                    similarity=sim,
                )
            )
        return RetrievalResult(
            support_status=RetrievalSupportStatus.SUPPORTED,
            fst_filter_applied=apply_fst,
            cutoff_used=cutoff,
            neighbors=neighbors,
        )
