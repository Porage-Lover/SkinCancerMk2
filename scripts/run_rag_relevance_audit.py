from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.core.schemas import AnalyzeResponse, StudyArm
from backend.services.rag_scribe import GUIDELINE_SOURCE_FAMILIES, GuidelineRetriever

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
STUDY_CACHE_DIR = PROJECT_ROOT / "data" / "study_cache"
PAPER_STATS_PATH = PROCESSED_DIR / "paper_stats_verified.json"

ALL_CANCER_PDFS = frozenset().union(*GUIDELINE_SOURCE_FAMILIES.values())


def _eval_mode(retriever: GuidelineRetriever, pool: list[dict[str, Any]], dx_lookup: dict[str, str], use_routing: bool) -> dict[str, Any]:
    records = []
    t0 = time.monotonic()
    for i, entry in enumerate(pool):
        cid = str(entry["case_id"])
        uid = str(entry["lesion_uid"])
        a4 = AnalyzeResponse.model_validate_json((STUDY_CACHE_DIR / cid / f"{StudyArm.ARM4_FULL_SYSTEM.value}.json").read_text())
        pred_dx = a4.predicted_11class.value if a4.predicted_11class is not None else "none"
        gt_dx = dx_lookup.get(uid, "nan")
        route_label, _, allowed = retriever.build_routing_plan(a4)
        routed_fam = (
            route_label.replace("cancer_", "")
            if (use_routing and route_label.startswith("cancer_"))
            else pred_dx
        )
        chunks = retriever.retrieve(a4, top_k=4, use_category_routing=use_routing)
        docs = [c.source_document for c in chunks]
        texts = [c.text.lower() for c in chunks]
        records.append(
            {
                "case_id": cid,
                "pred_dx": pred_dx,
                "routed_fam": routed_fam,
                "gt_dx": gt_dx,
                "triage_action": a4.triage_action.value,
                "route_label": route_label,
                "allowed_pdfs": allowed,
                "anatomical_domain": str(entry["anatomical_domain"]),
                "docs": docs,
                "has_invasive_staging_terms": any(
                    any(kw in t for kw in ("wide excision", "sentinel lymph node", "mohs micrographic", "margin"))
                    for t in texts
                ),
            }
        )
        if (i + 1) % 40 == 0 or (i + 1) == len(pool):
            print(f"    [{'routed' if use_routing else 'unfiltered'}] {i + 1}/{len(pool)} elapsed={time.monotonic() - t0:.1f}s", flush=True)

    def _score(subset: list[dict[str, Any]], key_field: str) -> dict[str, Any]:
        if not subset:
            return {"n": 0, "recall_at_4": None, "precision_at_4": None, "mrr_at_4": None, "wrong_cancer_bleed_rate": None}
        hits, precs, mrrs, bleeds = [], [], [], []
        for rec in subset:
            fam = GUIDELINE_SOURCE_FAMILIES[rec[key_field]]
            rel = [1 if d in fam else 0 for d in rec["docs"]]
            wrong_c = [1 if (d in ALL_CANCER_PDFS and d not in fam) else 0 for d in rec["docs"]]
            hits.append(1.0 if any(rel) else 0.0)
            precs.append(float(sum(rel) / max(1, len(rel))))
            bleeds.append(float(sum(wrong_c) / max(1, len(wrong_c))))
            rr = 0.0
            for rank, r_flag in enumerate(rel, start=1):
                if r_flag:
                    rr = 1.0 / rank
                    break
            mrrs.append(rr)
        return {
            "n": len(subset),
            "n_hits": int(sum(hits)),
            "recall_at_4": float(np.mean(hits)),
            "precision_at_4": float(np.mean(precs)),
            "mrr_at_4": float(np.mean(mrrs)),
            "wrong_cancer_bleed_rate": float(np.mean(bleeds)),
        }

    q_elig = [r for r in records if r["routed_fam"] in GUIDELINE_SOURCE_FAMILIES]
    gt_elig = [r for r in records if r["gt_dx"] in GUIDELINE_SOURCE_FAMILIES]
    other_72 = [r for r in records if r["gt_dx"] not in GUIDELINE_SOURCE_FAMILIES]
    low_risk_ben = [r for r in other_72 if r["triage_action"] == "LOW_RISK_MONITOR"]
    high_abstain_other = [r for r in other_72 if r["triage_action"] != "LOW_RISK_MONITOR"]

    def _source_match(sub: list[dict[str, Any]], expected_pdfs: frozenset[str]) -> dict[str, Any]:
        if not sub:
            return {"n": 0, "precision_at_4": None, "recall_at_4": None, "invasive_term_rate": None}
        precs = [sum(1 for d in r["docs"] if d in expected_pdfs) / max(1, len(r["docs"])) for r in sub]
        hits = [1.0 if any(d in expected_pdfs for d in r["docs"]) else 0.0 for r in sub]
        inv = [1.0 if r["has_invasive_staging_terms"] else 0.0 for r in sub]
        return {
            "n": len(sub),
            "recall_at_4": float(np.mean(hits)),
            "precision_at_4": float(np.mean(precs)),
            "invasive_term_rate": float(np.mean(inv)),
        }

    return {
        "query_to_guideline": {
            "OVERALL": _score(q_elig, "routed_fam"),
            "mel": _score([r for r in q_elig if r["routed_fam"] == "mel"], "routed_fam"),
            "bcc": _score([r for r in q_elig if r["routed_fam"] == "bcc"], "routed_fam"),
            "sccka_akiec": _score([r for r in q_elig if r["routed_fam"] in ("sccka", "akiec")], "routed_fam"),
        },
        "ground_truth_biopsy_to_guideline": {
            "OVERALL": _score(gt_elig, "gt_dx"),
            "mel": _score([r for r in gt_elig if r["gt_dx"] == "mel"], "gt_dx"),
            "bcc": _score([r for r in gt_elig if r["gt_dx"] == "bcc"], "gt_dx"),
            "sccka_akiec": _score([r for r in gt_elig if r["gt_dx"] in ("sccka", "akiec")], "gt_dx"),
            "acral_mel": _score([r for r in records if r["gt_dx"] == "mel" and r["anatomical_domain"] == "ACRAL_GLABROUS"], "gt_dx"),
        },
        "non_3class_72_cases": {
            "n_total": len(other_72),
            "low_risk_monitor_benign": _source_match(low_risk_ben, frozenset({"aad-melanoma.pdf"})),
            "high_risk_or_abstain_other": _source_match(high_abstain_other, frozenset({"aad-melanoma.pdf", "nccn-cutaneous-melanoma.pdf"})),
        },
    }


def main() -> int:
    pool = json.loads((STUDY_CACHE_DIR / "master_pool.json").read_text(encoding="utf-8"))
    clean_df = pd.read_parquet(PROCESSED_DIR / "master_index_clean_eval.parquet")
    dx_lookup = clean_df.set_index("lesion_uid")["dx_11class"].astype(str).to_dict()

    retriever = GuidelineRetriever()
    assert retriever._ensure_loaded(), "ChromaDB store unavailable"
    print("=== Phase 4.1: Unfiltered vs. Category-Routed RAG Audit (120 cases) ===", flush=True)
    unfiltered = _eval_mode(retriever, pool, dx_lookup, use_routing=False)
    routed = _eval_mode(retriever, pool, dx_lookup, use_routing=True)

    for label, res in [("UNFILTERED", unfiltered), ("CATEGORY-ROUTED", routed)]:
        qo = res["query_to_guideline"]["OVERALL"]
        go = res["ground_truth_biopsy_to_guideline"]["OVERALL"]
        nb = res["non_3class_72_cases"]["low_risk_monitor_benign"]
        print(
            f"  [{label:15s}] Q->G Rec@4={100*qo['recall_at_4']:.1f}% Prec@4={100*qo['precision_at_4']:.1f}% "
            f"Bleed={100*qo['wrong_cancer_bleed_rate']:.1f}% MRR={qo['mrr_at_4']:.3f} | "
            f"GT->G Rec@4={100*go['recall_at_4']:.1f}% Prec@4={100*go['precision_at_4']:.1f}% | "
            f"LowRisk72 (n={nb['n']}) AAD-mel Prec@4={100*nb['precision_at_4']:.1f}% inv_terms={100*nb['invasive_term_rate']:.1f}%",
            flush=True,
        )

    # Also update exact MedSAM 869/877 validation count record (Phase 4.2)
    stats = json.loads(PAPER_STATS_PATH.read_text(encoding="utf-8"))
    stats["rag_retrieval_relevance_audit_v2"] = {
        "unfiltered": unfiltered,
        "category_routed": routed,
    }
    vc = stats["pipeline_module_audits"]["medsam_qc_gate_extended"]["val_calibrated_gate"]
    vc["n_val_in_scope"] = 877
    vc["n_val_valid_roi_masks"] = 869
    vc["n_val_empty_or_tiny_masks"] = 8
    vc["val_count_note"] = "611 non-acral derm/paired + 73 acral derm + 185 clinical = 869 valid ROI masks + 8 empty/degenerate (<0.005) = 877 in-scope validation images."
    PAPER_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved rag_retrieval_relevance_audit_v2 & MedSAM 869/877 note to {PAPER_STATS_PATH.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
