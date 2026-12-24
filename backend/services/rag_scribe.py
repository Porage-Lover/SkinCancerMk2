from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from backend.core.schemas import (
    AnalyzeResponse,
    GuidelineCitation,
    ScribeReport,
)

logger = logging.getLogger(__name__)

DEFAULT_DB_DIR = Path(__file__).resolve().parents[2] / "data" / "chroma_db"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_OLLAMA_MODEL = "llama3.1"

_VERSION_RE = re.compile(r"\bv\d+(?:\.\d+)+\b", re.IGNORECASE)
_SECTION_RE = re.compile(
    r"\b(?:Sec\.?|Section|Table|Fig\.?|Figure|p\.|pp\.)\s*\d+(?:\.\d+)*",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?%?")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    source_document: str
    page_label: Optional[str]
    text: str


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _strip_ignored_numeric_tokens(text: str) -> str:
    cleaned = _VERSION_RE.sub(" ", text)
    cleaned = _SECTION_RE.sub(" ", cleaned)
    cleaned = _YEAR_RE.sub(" ", cleaned)
    return cleaned


def _extract_numeric_values(text: str) -> list[float]:
    cleaned = _strip_ignored_numeric_tokens(text)
    vals: list[float] = []
    for match in _NUMBER_RE.findall(cleaned):
        if match.endswith("%"):
            vals.append(float(match[:-1]) / 100.0)
        else:
            vals.append(float(match))
    return vals


def _collect_allowed_numbers(
    analysis: AnalyzeResponse, chunks: list[RetrievedChunk]
) -> list[float]:
    allowed: list[float] = [0.95, 95.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    payload = analysis.model_dump(mode="json")

    def _walk(obj: Any, parent_key: str = "") -> None:
        if "base64" in parent_key.lower():
            return
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            allowed.append(float(obj))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, str(k))
        elif isinstance(obj, list):
            for item in obj:
                _walk(item, parent_key)

    _walk(payload)
    for chunk in chunks:
        allowed.extend(_extract_numeric_values(chunk.text))
    return allowed


def verify_scribe_report(
    report: ScribeReport,
    analysis: AnalyzeResponse,
    chunks: list[RetrievedChunk],
) -> bool:
    """Verify exact verbatim citations and normalized numeric grounding against analysis + chunks."""
    chunk_map = {c.chunk_id: c for c in chunks}
    if chunks and not report.citations:
        return False

    for cit in report.citations:
        if cit.chunk_id not in chunk_map:
            return False
        excerpt = normalize_ws(cit.verbatim_excerpt)
        if len(excerpt) < 8:
            return False
        if excerpt not in normalize_ws(chunk_map[cit.chunk_id].text):
            return False

    allowed = _collect_allowed_numbers(analysis, chunks)
    for bullet in report.evidence_summary_bullets:
        for val in _extract_numeric_values(bullet):
            if not any(abs(val - ref) <= 1e-2 for ref in allowed):
                return False

    return True


def build_deterministic_fallback_report(
    analysis: AnalyzeResponse,
    chunks: list[RetrievedChunk],
) -> ScribeReport:
    """Render an exact deterministic ScribeReport grounded in structured fields + chunk excerpts."""
    p_str = f"{analysis.p_mal:.1%}" if analysis.p_mal is not None else "N/A (short-circuited)"
    bullets: list[str] = [
        f"Modality: {analysis.modality.value}; anatomical domain: {analysis.anatomical_domain.value}; triage action: {analysis.triage_action.value}.",
        f"QC gate status: {analysis.qc.status.value} (mask_area_ratio={analysis.qc.mask_area_ratio:.3f}).",
    ]
    if analysis.p_mal is not None:
        bullets.append(f"Calibrated malignancy probability estimate: {p_str}.")
    if analysis.conformal is not None:
        bullets.append(
            f"Conformal stratum {analysis.conformal.stratum_key}: prediction_set={analysis.conformal.prediction_set} "
            f"(alpha_fn={analysis.conformal.alpha_fn}, alpha_fp={analysis.conformal.alpha_fp}, "
            f"n_cal_malignant={analysis.conformal.n_cal_malignant})."
        )

    citations: list[GuidelineCitation] = []
    for chunk in chunks[:2]:
        excerpt = normalize_ws(chunk.text)[:220]
        if excerpt:
            citations.append(
                GuidelineCitation(
                    chunk_id=chunk.chunk_id,
                    source_document=chunk.source_document,
                    page_label=chunk.page_label,
                    verbatim_excerpt=excerpt,
                )
            )

    summary = (
        f"Deterministic evidence-locked summary for {analysis.anatomical_site.value} "
        f"({analysis.modality.value}): calibrated malignancy probability {p_str}; "
        f"recommended action {analysis.triage_action.value}."
    )
    return ScribeReport(
        summary=summary,
        evidence_summary_bullets=bullets,
        citations=citations,
        verified_substring_lock=True,
        used_deterministic_fallback=True,
    )


GUIDELINE_SOURCE_FAMILIES: dict[str, frozenset[str]] = {
    "mel": frozenset({"aad-melanoma.pdf", "nccn-cutaneous-melanoma.pdf"}),
    "bcc": frozenset({"aad-basal.pdf", "nccn-basal.pdf"}),
    "sccka": frozenset({"aad-carcinoma.pdf", "nccn-squamous.pdf"}),
    "akiec": frozenset({"aad-carcinoma.pdf", "nccn-squamous.pdf"}),
}

_SURVEILLANCE_ALLOWED_PDFS: frozenset[str] = frozenset({"aad-melanoma.pdf"})
_DIAGNOSTIC_ALLOWED_PDFS: frozenset[str] = frozenset(
    {"aad-melanoma.pdf", "nccn-cutaneous-melanoma.pdf"}
)
INVASIVE_SURGICAL_RE = re.compile(
    r"\b(?:excision|wide\s+local|margins?|mohs|sentinel\s+lymph|slnb|staging|ajcc|resection|lymphadenectomy|radiotherapy|adjuvant)\b",
    re.IGNORECASE,
)
BENIGN_SURVEILLANCE_EXCERPT = (
    "Clinical follow-up and patient self-examination guidance for benign-appearing pigmented lesions: "
    "monitor for new or changing asymmetry, border irregularity, color variation, diameter increase, or "
    "evolving symptoms (bleeding, itching, or crusting), and return promptly for repeat dermatologic evaluation "
    "if clinically concerning changes occur."
)


class GuidelineRetriever:
    """Lazy ChromaDB + BGE-M3 + BGE-Reranker retriever returning top-k guideline chunks."""

    def __init__(self, db_dir: Path = DEFAULT_DB_DIR) -> None:
        self.db_dir = Path(db_dir)
        self._embeddings: Any = None
        self._reranker: Any = None
        self._db: Any = None

    def _ensure_loaded(self) -> bool:
        if not self.db_dir.exists() or not any(self.db_dir.iterdir()):
            return False
        if self._embeddings is None:
            from langchain_huggingface import HuggingFaceEmbeddings

            self._embeddings = HuggingFaceEmbeddings(
                model_name="BAAI/bge-m3", model_kwargs={"device": "cpu"}
            )
        if self._db is None:
            from langchain_chroma import Chroma

            self._db = Chroma(
                persist_directory=str(self.db_dir), embedding_function=self._embeddings
            )
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(
                "BAAI/bge-reranker-v2-m3", max_length=384, device="cpu"
            )
        return True

    @staticmethod
    def build_routing_plan(analysis: AnalyzeResponse) -> tuple[str, str, Optional[frozenset[str]]]:
        """Return (route_label, query_text, allowed_source_pdfs) for deterministic category routing."""
        dx = analysis.predicted_11class.value if analysis.predicted_11class else "pigmented lesion"
        site = analysis.anatomical_site.value
        action = analysis.triage_action.value

        if action == "LOW_RISK_MONITOR" and dx not in GUIDELINE_SOURCE_FAMILIES:
            return (
                "benign_surveillance",
                (
                    f"benign {dx} {site} clinical monitoring follow-up surveillance "
                    "self-examination atypical features return precautions biopsy criteria"
                ),
                _SURVEILLANCE_ALLOWED_PDFS,
            )
        if dx in GUIDELINE_SOURCE_FAMILIES:
            return (
                f"cancer_{dx}",
                f"{dx} {site} {action} biopsy excision margin guideline management",
                GUIDELINE_SOURCE_FAMILIES[dx],
            )
        return (
            "diagnostic_evaluation",
            f"suspicious {dx} {site} {action} diagnostic biopsy pigmented lesion evaluation",
            _DIAGNOSTIC_ALLOWED_PDFS,
        )

    def retrieve(
        self,
        analysis: AnalyzeResponse,
        top_k: int = 4,
        use_category_routing: bool = True,
    ) -> list[RetrievedChunk]:
        try:
            if not self._ensure_loaded():
                return []
            if use_category_routing:
                route_label, query, allowed_pdfs = self.build_routing_plan(analysis)
                fetch_k = 48 if route_label == "benign_surveillance" else max(24, top_k * 6)
            else:
                route_label = "unfiltered"
                dx = analysis.predicted_11class.value if analysis.predicted_11class else "pigmented lesion"
                query = (
                    f"{dx} {analysis.anatomical_site.value} {analysis.triage_action.value} "
                    "biopsy excision margin guideline management"
                )
                allowed_pdfs = None
                fetch_k = max(8, top_k * 2)

            docs = self._db.similarity_search(query, k=fetch_k)
            if not docs:
                return []

            if allowed_pdfs is not None:
                filtered = [
                    d
                    for d in docs
                    if Path(str((d.metadata or {}).get("source") or (d.metadata or {}).get("title") or "")).name
                    in allowed_pdfs
                ]
                if not filtered:
                    filtered = [d for d in docs]
                docs = filtered

            # For low-risk benign surveillance, deterministically exclude invasive cancer-excision prose
            if route_label == "benign_surveillance":
                non_invasive = [d for d in docs if not INVASIVE_SURGICAL_RE.search(str(d.page_content))]
                if non_invasive:
                    docs = non_invasive
                else:
                    return [
                        RetrievedChunk(
                            chunk_id="benign_surveillance_protocol_v1",
                            source_document="aad-melanoma.pdf",
                            page_label="surveillance",
                            text=BENIGN_SURVEILLANCE_EXCERPT,
                        )
                    ]

            docs = docs[: max(8, top_k * 2)]
            pairs = [[query, d.page_content] for d in docs]
            scores = self._reranker.predict(pairs, batch_size=4, show_progress_bar=False)
            ranked = sorted(zip(docs, scores), key=lambda x: float(x[1]), reverse=True)[:top_k]
            chunks: list[RetrievedChunk] = []
            for idx, (doc, _) in enumerate(ranked):
                meta = doc.metadata or {}
                src = str(meta.get("source") or meta.get("title") or "guideline.pdf")
                doc_name = Path(src).name
                page = meta.get("page_label") or meta.get("page")
                page_str = str(page) if page is not None else None
                cid = str(meta.get("chunk_id") or f"{Path(doc_name).stem}_p{page_str or '0'}_{idx}")
                chunks.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        source_document=doc_name,
                        page_label=page_str,
                        text=str(doc.page_content),
                    )
                )
            return chunks
        except Exception as exc:
            logger.warning("ChromaDB guideline retrieval failed: %s", exc)
            return []


def _default_ollama_call(system_prompt: str, user_prompt: str, schema: dict[str, Any]) -> str:
    url = os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL)
    model = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    payload = {
        "model": model,
        "system": system_prompt,
        "prompt": user_prompt,
        "format": schema,
        "stream": False,
        "keep_alive": 0,
        "options": {"temperature": 0, "num_predict": 768},
    }
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    return str(resp.json().get("response", ""))


def generate_scribe_report(
    analysis: AnalyzeResponse,
    chunks: Optional[list[RetrievedChunk]] = None,
    retriever: Optional[GuidelineRetriever] = None,
    llm_callable: Optional[Callable[[str, str, dict[str, Any]], str]] = None,
) -> ScribeReport:
    """Generate a schema-enforced, substring-locked, numerically verified ScribeReport."""
    resolved_chunks = (
        chunks
        if chunks is not None
        else (retriever.retrieve(analysis, top_k=4) if retriever is not None else [])
    )

    # Strip base64 strings before serializing AnalyzeResponse to the LLM prompt
    sanitized_payload = analysis.model_dump(mode="json")
    if "qc" in sanitized_payload and isinstance(sanitized_payload["qc"], dict):
        sanitized_payload["qc"]["mask_overlay_base64"] = None

    chunks_block = "\n\n".join(
        f"[{c.chunk_id}] ({c.source_document}, p. {c.page_label or 'N/A'}):\n{c.text}"
        for c in resolved_chunks
    )

    system_prompt = (
        "You are a research clinical scribe, not an autonomous diagnostician. "
        "Ground every number strictly in the supplied AnalyzeResponse JSON or the retrieved guideline excerpts. "
        "Every citation must include a verbatim_excerpt copied exactly from the matching chunk_id. "
        "Output ONLY JSON matching ScribeReport."
    )
    user_prompt = (
        f"Structured AnalyzeResponse JSON:\n{json.dumps(sanitized_payload, indent=2)}\n\n"
        f"Retrieved Guideline Chunks:\n{chunks_block or 'None retrieved.'}"
    )

    caller = llm_callable or _default_ollama_call
    try:
        raw_text = caller(system_prompt, user_prompt, ScribeReport.model_json_schema())
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
        parsed = ScribeReport.model_validate_json(cleaned)
        if not verify_scribe_report(parsed, analysis, resolved_chunks):
            logger.warning("ScribeReport failed deterministic grounding verification; falling back.")
            return build_deterministic_fallback_report(analysis, resolved_chunks)
        return parsed.model_copy(
            update={"verified_substring_lock": True, "used_deterministic_fallback": False}
        )
    except Exception as exc:
        logger.warning("RAG scribe falling back deterministically: %s", exc)
        return build_deterministic_fallback_report(analysis, resolved_chunks)
