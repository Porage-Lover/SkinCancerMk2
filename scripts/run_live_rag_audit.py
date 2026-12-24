from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import requests

from backend.core.schemas import AnalyzeResponse, ScribeReport
from backend.services.rag_scribe import (
    DEFAULT_OLLAMA_URL,
    GuidelineRetriever,
    RetrievedChunk,
    _collect_allowed_numbers,
    _extract_numeric_values,
    build_deterministic_fallback_report,
    normalize_ws,
    verify_scribe_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDY_CACHE_DIR = PROJECT_ROOT / "data" / "study_cache"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT_AUDIT_PATH = PROCESSED_DIR / "rag_faithfulness_audit.json"
PAPER_STATS_PATH = PROCESSED_DIR / "paper_stats_verified.json"
DETAILS_PATH = PROCESSED_DIR / "rag_live_audit_details.json"

OLLAMA_MODEL = "llama3.1:latest"


def _evaluate_substring(report: ScribeReport, chunks: list[RetrievedChunk]) -> bool:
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
    return True


def _evaluate_numeric(
    report: ScribeReport, analysis: AnalyzeResponse, chunks: list[RetrievedChunk]
) -> tuple[bool, list[float]]:
    allowed = _collect_allowed_numbers(analysis, chunks)
    bad: list[float] = []
    for bullet in report.evidence_summary_bullets:
        for val in _extract_numeric_values(bullet):
            if not any(abs(val - ref) <= 1e-2 for ref in allowed):
                bad.append(val)
    return (len(bad) == 0), bad


def _call_ollama_live(
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
    model: str = OLLAMA_MODEL,
    url: str = DEFAULT_OLLAMA_URL,
    keep_alive: str | int = "15m",
    timeout: int = 120,
) -> str:
    payload = {
        "model": model,
        "system": system_prompt,
        "prompt": user_prompt,
        "format": schema,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"temperature": 0, "num_predict": 768},
    }
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return str(resp.json().get("response", ""))


def run_audit() -> int:
    arm4_paths = sorted(STUDY_CACHE_DIR.glob("CASE_*/ARM4_FULL_SYSTEM.json"))
    n_total = len(arm4_paths)
    if n_total != 120:
        raise RuntimeError(f"Expected 120 cached Arm-4 cases, found {n_total}.")

    retriever = GuidelineRetriever()
    schema = ScribeReport.model_json_schema()

    first_schema_ok = 0
    first_substring_ok = 0
    first_numeric_ok = 0
    first_joint_ok = 0
    interception_count = 0
    llm_error_count = 0
    schema_fail_count = 0
    substring_fail_count = 0
    numeric_fail_count = 0
    both_sub_num_fail_count = 0

    post_schema_ok = 0
    post_substring_ok = 0
    post_numeric_ok = 0
    post_joint_ok = 0

    chunks_total = 0
    latencies: list[float] = []
    case_logs: list[dict[str, Any]] = []

    print(f"[live-rag-audit] Starting {n_total}-case audit with {OLLAMA_MODEL} at {DEFAULT_OLLAMA_URL}", flush=True)
    try:
        for idx, p in enumerate(arm4_paths, start=1):
            case_id = p.parent.name
            analysis = AnalyzeResponse.model_validate_json(p.read_text(encoding="utf-8"))
            chunks = retriever.retrieve(analysis, top_k=4)
            chunks_total += len(chunks)

            sanitized = analysis.model_dump(mode="json")
            if "qc" in sanitized and isinstance(sanitized["qc"], dict):
                sanitized["qc"]["mask_overlay_base64"] = None

            chunks_block = "\n\n".join(
                f"[{c.chunk_id}] ({c.source_document}, p. {c.page_label or 'N/A'}):\n{c.text}"
                for c in chunks
            )
            system_prompt = (
                "You are a research clinical scribe, not an autonomous diagnostician. "
                "Ground every number strictly in the supplied AnalyzeResponse JSON or the retrieved guideline excerpts. "
                "Every citation must include a verbatim_excerpt copied exactly from the matching chunk_id. "
                "Output ONLY JSON matching ScribeReport."
            )
            user_prompt = (
                f"Structured AnalyzeResponse JSON:\n{json.dumps(sanitized, indent=2)}\n\n"
                f"Retrieved Guideline Chunks:\n{chunks_block or 'None retrieved.'}"
            )

            t0 = time.monotonic()
            reasons: list[str] = []
            bad_nums: list[float] = []
            raw_schema_ok = False
            raw_sub_ok = False
            raw_num_ok = False
            raw_joint_ok = False
            final_report: ScribeReport

            try:
                raw_text = _call_ollama_live(system_prompt, user_prompt, schema)
                lat = time.monotonic() - t0
                latencies.append(lat)
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
                try:
                    parsed = ScribeReport.model_validate_json(cleaned)
                    raw_schema_ok = True
                    raw_sub_ok = _evaluate_substring(parsed, chunks)
                    raw_num_ok, bad_nums = _evaluate_numeric(parsed, analysis, chunks)
                    raw_joint_ok = verify_scribe_report(parsed, analysis, chunks)
                    if not raw_sub_ok:
                        reasons.append("substring_failure")
                    if not raw_num_ok:
                        reasons.append("numeric_failure")
                    if raw_joint_ok:
                        final_report = parsed.model_copy(
                            update={"verified_substring_lock": True, "used_deterministic_fallback": False}
                        )
                    else:
                        final_report = build_deterministic_fallback_report(analysis, chunks)
                except Exception as parse_exc:
                    reasons.append(f"schema_failure:{type(parse_exc).__name__}")
                    final_report = build_deterministic_fallback_report(analysis, chunks)
            except Exception as llm_exc:
                lat = time.monotonic() - t0
                latencies.append(lat)
                llm_error_count += 1
                reasons.append(f"llm_error:{type(llm_exc).__name__}")
                final_report = build_deterministic_fallback_report(analysis, chunks)

            if raw_schema_ok:
                first_schema_ok += 1
            else:
                if not any(r.startswith("llm_error") for r in reasons):
                    schema_fail_count += 1
            if raw_sub_ok:
                first_substring_ok += 1
            elif raw_schema_ok:
                substring_fail_count += 1
            if raw_num_ok:
                first_numeric_ok += 1
            elif raw_schema_ok:
                numeric_fail_count += 1
            if raw_schema_ok and (not raw_sub_ok) and (not raw_num_ok):
                both_sub_num_fail_count += 1

            if raw_joint_ok:
                first_joint_ok += 1
            else:
                interception_count += 1

            # Independently verify final emitted ScribeReport
            try:
                ScribeReport.model_validate_json(final_report.model_dump_json())
                p_schema = True
            except Exception:
                p_schema = False
            p_sub = _evaluate_substring(final_report, chunks) if p_schema else False
            p_num = _evaluate_numeric(final_report, analysis, chunks)[0] if p_schema else False
            p_joint = verify_scribe_report(final_report, analysis, chunks) if p_schema else False
            if p_schema:
                post_schema_ok += 1
            if p_sub:
                post_substring_ok += 1
            if p_num:
                post_numeric_ok += 1
            if p_joint:
                post_joint_ok += 1

            case_logs.append(
                {
                    "case_id": case_id,
                    "latency_sec": round(lat, 3),
                    "n_chunks": len(chunks),
                    "first_pass_schema_ok": raw_schema_ok,
                    "first_pass_substring_ok": raw_sub_ok,
                    "first_pass_numeric_ok": raw_num_ok,
                    "first_pass_joint_ok": raw_joint_ok,
                    "intercepted_fallback": not raw_joint_ok,
                    "reasons": reasons,
                    "bad_numbers": bad_nums[:8],
                    "post_verifier_ok": p_joint,
                }
            )
            if idx == 1 or idx % 10 == 0 or idx == n_total:
                print(
                    f"[{idx:3d}/{n_total}] {case_id} lat={lat:.1f}s "
                    f"1st_ok={first_joint_ok}/{idx} sub={first_substring_ok}/{idx} "
                    f"num={first_numeric_ok}/{idx} schema={first_schema_ok}/{idx} "
                    f"intercepted={interception_count}/{idx}",
                    flush=True,
                )
    finally:
        # Release llama3.1 from memory cleanly without killing user's Ollama daemon
        try:
            requests.post(
                DEFAULT_OLLAMA_URL,
                json={"model": OLLAMA_MODEL, "keep_alive": 0},
                timeout=10,
            )
        except Exception:
            pass

    mean_lat = float(sum(latencies) / max(len(latencies), 1))
    audit_payload: dict[str, Any] = {
        "mode": "live_ollama",
        "ollama_model": OLLAMA_MODEL,
        "ollama_url": DEFAULT_OLLAMA_URL,
        "n_audited": n_total,
        "mean_chunks_retrieved": float(chunks_total / n_total),
        "mean_latency_sec": round(mean_lat, 3),
        "total_duration_sec": round(float(sum(latencies)), 2),
        # First-pass live LLM counts & rates
        "first_pass_json_schema_count": first_schema_ok,
        "first_pass_json_schema_compliance_rate": float(first_schema_ok / n_total),
        "first_pass_verbatim_substring_count": first_substring_ok,
        "first_pass_verbatim_substring_pass_rate": float(first_substring_ok / n_total),
        "first_pass_numeric_grounding_count": first_numeric_ok,
        "first_pass_numeric_grounding_pass_rate": float(first_numeric_ok / n_total),
        "first_pass_joint_verification_count": first_joint_ok,
        "first_pass_joint_verification_pass_rate": float(first_joint_ok / n_total),
        "interception_count": interception_count,
        "verifier_interception_fallback_rate": float(interception_count / n_total),
        "failure_breakdown": {
            "llm_error": llm_error_count,
            "schema_failure": schema_fail_count,
            "substring_failure": substring_fail_count,
            "numeric_failure": numeric_fail_count,
            "both_substring_and_numeric_failure": both_sub_num_fail_count,
        },
        # Post-verifier final emitted ScribeReport counts & rates
        "post_verifier_json_schema_compliance_rate": float(post_schema_ok / n_total),
        "post_verifier_verbatim_substring_lock_rate": float(post_substring_ok / n_total),
        "post_verifier_numeric_grounding_pass_rate": float(post_numeric_ok / n_total),
        "post_verifier_final_grounding_rate": float(post_joint_ok / n_total),
        # Backward-compatible summary aliases reflecting post-verifier guarantees
        "json_schema_compliance_rate": float(post_schema_ok / n_total),
        "verbatim_substring_lock_rate": float(post_substring_ok / n_total),
        "numeric_grounding_pass_rate": float(post_numeric_ok / n_total),
        "deterministic_fallback_rate": float(interception_count / n_total),
    }

    OUT_AUDIT_PATH.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    DETAILS_PATH.write_text(json.dumps(case_logs, indent=2), encoding="utf-8")

    # Patch ONLY rag_faithfulness_audit_120 in paper_stats_verified.json
    stats = json.loads(PAPER_STATS_PATH.read_text(encoding="utf-8"))
    stats["rag_faithfulness_audit_120"] = audit_payload
    PAPER_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\n=== LIVE 120/120 OLLAMA RAG AUDIT COMPLETE ===", flush=True)
    print(json.dumps(audit_payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_audit())
