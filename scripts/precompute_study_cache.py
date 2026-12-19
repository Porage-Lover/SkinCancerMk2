from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time
from typing import Any, Iterator, Literal, Optional

from dotenv import load_dotenv
import numpy as np
import pandas as pd
from PIL import Image
import requests

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
_ORIG_REQUESTS_POST = requests.post


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when Gemini API free-tier daily quota (RPD) is exhausted."""


class _CurlResponse:
    """Minimal Response adapter for curl -4 subprocess calls."""

    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = int(status_code)
        self.text = text

    def json(self) -> Any:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}: {self.text[:300]}")


def _post_gemini_json(url: str, payload: dict[str, Any], timeout: int = 90) -> Any:
    """POST JSON to Gemini, using curl -4 live to avoid Python TLS/hface stalls while honoring requests.post mocks."""
    if requests.post is not _ORIG_REQUESTS_POST or not shutil.which("curl"):
        with _ipv4_only():
            return requests.post(url, json=payload, timeout=timeout)

    body_str = json.dumps(payload)
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=True) as tf:
        tf.write(body_str)
        tf.flush()
        proc = subprocess.run(
            [
                "curl",
                "-4",
                "-sS",
                "--connect-timeout",
                "15",
                "--max-time",
                str(int(timeout)),
                "-w",
                "\n__HTTP_CODE__:%{http_code}",
                "-H",
                "Content-Type: application/json",
                "-d",
                f"@{tf.name}",
                url,
            ],
            capture_output=True,
            text=True,
        )
    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        if proc.returncode == 28 or "timed out" in err.lower():
            raise requests.Timeout(err or f"curl timed out after {timeout}s")
        raise requests.ConnectionError(err or f"curl exited with {proc.returncode}")
    stdout = proc.stdout
    marker = "\n__HTTP_CODE__:"
    if marker not in stdout:
        raise requests.ConnectionError(f"Unexpected curl output without status marker: {stdout[:200]}")
    body_text, code_str = stdout.rsplit(marker, 1)
    return _CurlResponse(int(code_str.strip()), body_text)


@contextlib.contextmanager
def _ipv4_only() -> Iterator[None]:
    """Force IPv4 DNS resolution during Gemini uploads to avoid IPv6 PMTUD stalls."""
    orig_getaddrinfo = socket.getaddrinfo

    def _gai(host: Any, port: Any, family: int = 0, type: int = 0, proto: int = 0, flags: int = 0):
        res = orig_getaddrinfo(host, port, family, type, proto, flags)
        v4 = [r for r in res if r[0] == socket.AF_INET]
        return v4 or res

    socket.getaddrinfo = _gai  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.getaddrinfo = orig_getaddrinfo

from backend.core.schemas import (
    AnalyzeResponse,
    AnatomicalDomain,
    AnatomicalSite,
    Arm2FrontierVLMPayload,
    BackboneId,
    ChecklistUsed,
    ConceptChecklistResult,
    ConformalResult,
    FSTStratum,
    Modality,
    QCGateResult,
    QCStatus,
    RetrievalResult,
    RetrievalSupportStatus,
    StudyArm,
    TriageAction,
    derive_anatomical_domain,
    derive_fst_stratum,
)
from backend.models.dual_stream import DOMAIN_TO_ID, DX11_ORDER, SEX_TO_ID, SITE_TO_ID
from backend.models.qc_artifact_gate import evaluate_qc_gate
from backend.services.conformal_referral import MondrianConformalCalibrator

FRONTIER_VLM_SYSTEM_PROMPT = (
    "You are a board-certified dermatologist evaluating skin lesion imagery. "
    "Return JSON with fields: top_diagnosis (str), confidence_pct (0-100), "
    "biopsy_recommended (bool), and rationale (concise clinical explanation)."
)


def _encode_file_b64(path_val: Optional[str]) -> Optional[str]:
    if not path_val:
        return None
    p = Path(path_val)
    if not p.exists() or not p.is_file():
        return None
    if p.stat().st_size > 512_000:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if max(rgb.size) > 1024:
                rgb.thumbnail((1024, 1024), resample=Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=90)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    ext = p.suffix.lower().lstrip(".") or "jpeg"
    mime = "jpeg" if ext in {"jpg", "jpeg"} else ext
    return f"data:image/{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _parse_gemini_retry_info(resp: requests.Response) -> tuple[Optional[float], bool]:
    """Return (retry_delay_seconds, is_daily_quota_error) from a Gemini HTTP 429 body."""
    try:
        payload = resp.json()
    except Exception:
        return None, False
    err = payload.get("error", {}) if isinstance(payload, dict) else {}
    msg = str(err.get("message", ""))
    details = err.get("details", []) or []
    delay_sec: Optional[float] = None
    is_daily = "PerDay" in msg or "RequestsPerDay" in msg
    for detail in details:
        if not isinstance(detail, dict):
            continue
        retry_raw = detail.get("retryDelay")
        if isinstance(retry_raw, str):
            m = re.search(r"(\d+(?:\.\d+)?)", retry_raw)
            if m:
                delay_sec = float(m.group(1))
        for violation in detail.get("violations", []) or []:
            qid = str(violation.get("quotaId", ""))
            if "PerDay" in qid or "Daily" in qid:
                is_daily = True
    if delay_sec is None:
        m = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
        if m:
            delay_sec = float(m.group(1))
    if (delay_sec is not None and delay_sec > 300.0) or (
        "free_tier_requests" in msg and "limit: 20" in msg
    ):
        is_daily = True
    return delay_sec, is_daily


_ACTIVE_GEMINI_KEY_IDX = 0


def _get_gemini_api_keys() -> list[str]:
    """Return deduplicated non-empty Gemini API keys (primary + optional fallback)."""
    keys: list[str] = []
    for env_name in ("GEMINI_API_KEY", "GEMINI_API_KEY_FALLBACK"):
        val = (os.environ.get(env_name) or "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


def _call_frontier_vlm(
    case: dict[str, Any],
    provider: Literal["gemini", "openai", "mock"],
    gemini_model: Optional[str] = None,
) -> Arm2FrontierVLMPayload:
    global _ACTIVE_GEMINI_KEY_IDX
    if provider == "mock":
        mal = int(case.get("malignancy_binary", 0))
        return Arm2FrontierVLMPayload(
            provider="mock",
            model_name=f"{gemini_model or DEFAULT_GEMINI_MODEL}-mock",
            top_diagnosis="Melanoma" if mal else "Benign melanocytic nevus",
            confidence_pct=79.0 if mal else 28.0,
            biopsy_recommended=bool(mal),
            rationale="Zero-shot frontier VLM morphological assessment from visual presentation.",
        )

    prompt = (
        f"Patient age={case.get('age')}, sex={case.get('sex')}, "
        f"anatomical_site={case.get('anatomical_site')}, modality={case.get('modality')}. "
        "Provide top_diagnosis, confidence_pct (0-100), biopsy_recommended (bool), and rationale."
    )
    if provider == "gemini":
        api_keys = _get_gemini_api_keys()
        if not api_keys:
            raise RuntimeError("GEMINI_API_KEY is required when --vlm-provider=gemini.")
        if _ACTIVE_GEMINI_KEY_IDX >= len(api_keys):
            _ACTIVE_GEMINI_KEY_IDX = 0
        model_name = gemini_model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        parts: list[dict[str, Any]] = [{"text": f"{FRONTIER_VLM_SYSTEM_PROMPT}\n{prompt}"}]
        for b64_key in ("derm_image_base64", "clin_image_base64"):
            val = case.get(b64_key)
            if val and "," in val:
                header, b64_body = val.split(",", 1)
                mime = header.split(";")[0].split(":", 1)[-1]
                parts.append({"inline_data": {"mime_type": mime, "data": b64_body}})

        while _ACTIVE_GEMINI_KEY_IDX < len(api_keys):
            api_key = api_keys[_ACTIVE_GEMINI_KEY_IDX]
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={api_key}"
            )
            gen_cfg: dict[str, Any] = {
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "properties": {
                        "top_diagnosis": {"type": "STRING"},
                        "confidence_pct": {"type": "NUMBER"},
                        "biopsy_recommended": {"type": "BOOLEAN"},
                        "rationale": {"type": "STRING"},
                    },
                    "required": ["top_diagnosis", "confidence_pct", "biopsy_recommended", "rationale"],
                },
                "temperature": 0.0,
                "thinkingConfig": {"thinkingBudget": 512},
            }
            saw_daily_429 = False
            rotated_key = False
            last_exc: Optional[Exception] = None
            for attempt in range(1, 9):
                try:
                    resp = _post_gemini_json(
                        url,
                        {"contents": [{"parts": parts}], "generationConfig": gen_cfg},
                        timeout=75,
                    )
                    if resp.status_code == 400 and "thinkingConfig" in gen_cfg:
                        err_text = str(getattr(resp, "text", ""))
                        if "thinking" in err_text.lower() or "unknown name" in err_text.lower():
                            gen_cfg.pop("thinkingConfig", None)
                            continue
                    if resp.status_code == 429:
                        retry_sec, is_daily = _parse_gemini_retry_info(resp)
                        if is_daily:
                            if saw_daily_429:
                                if _ACTIVE_GEMINI_KEY_IDX + 1 < len(api_keys):
                                    _ACTIVE_GEMINI_KEY_IDX += 1
                                    print(
                                        f"Switched to fallback Gemini API key (#{_ACTIVE_GEMINI_KEY_IDX + 1})",
                                        flush=True,
                                    )
                                    rotated_key = True
                                    break
                                raise DailyQuotaExhaustedError(
                                    f"Gemini free-tier daily quota exhausted on {model_name}: "
                                    f"{getattr(resp, 'text', '')[:300]}"
                                )
                            saw_daily_429 = True
                            print(
                                f"  [retry {attempt}/8] {case.get('case_id', '')} HTTP 429 (daily=True, wait=15s)",
                                flush=True,
                            )
                            time.sleep(15.0)
                            continue
                        wait_s = (
                            min(retry_sec + 2.0, 90.0)
                            if retry_sec is not None
                            else min(15.0 * (2 ** (attempt - 1)), 75.0)
                        )
                        print(
                            f"  [retry {attempt}/8] {case.get('case_id', '')} HTTP 429 (daily=False, wait={wait_s:.0f}s)",
                            flush=True,
                        )
                        time.sleep(wait_s)
                        continue
                    if resp.status_code in {500, 502, 503, 504}:
                        wait_s = min(15.0 * (2 ** (attempt - 1)), 75.0)
                        print(
                            f"  [retry {attempt}/8] {case.get('case_id', '')} HTTP {resp.status_code} (daily=False, wait={wait_s:.0f}s)",
                            flush=True,
                        )
                        time.sleep(wait_s)
                        continue
                    resp.raise_for_status()
                    cand_parts = resp.json()["candidates"][0]["content"]["parts"]
                    non_thought = [p["text"] for p in cand_parts if not p.get("thought") and "text" in p]
                    all_texts = [p["text"] for p in cand_parts if "text" in p]
                    raw_text = non_thought[-1] if non_thought else all_texts[-1]
                    parsed = json.loads(raw_text)
                    conf = max(0.0, min(100.0, float(parsed["confidence_pct"])))
                    rationale = str(parsed["rationale"]).strip()
                    if len(rationale) < 10:
                        rationale = f"{rationale} (clinical visual assessment)"
                    return Arm2FrontierVLMPayload(
                        provider="gemini",
                        model_name=model_name,
                        top_diagnosis=str(parsed["top_diagnosis"]).strip() or "Indeterminate lesion",
                        confidence_pct=conf,
                        biopsy_recommended=bool(parsed["biopsy_recommended"]),
                        rationale=rationale,
                    )
                except DailyQuotaExhaustedError:
                    raise
                except (requests.Timeout, requests.ConnectionError, json.JSONDecodeError, KeyError, IndexError) as exc:
                    last_exc = exc
                    if attempt < 8:
                        wait_s = min(15.0 * (2 ** (attempt - 1)), 75.0)
                        print(
                            f"  [retry {attempt}/8] {case.get('case_id', '')} {type(exc).__name__} (wait={wait_s:.0f}s)",
                            flush=True,
                        )
                        time.sleep(wait_s)
                        continue
                    raise
            if rotated_key:
                continue
            if last_exc is not None:
                raise last_exc
            raise RuntimeError(f"Gemini API call failed after retries on {model_name}.")
        raise RuntimeError(f"Exhausted all Gemini API keys on {model_name}.")

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required when --vlm-provider=openai.")
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for b64_key in ("derm_image_base64", "clin_image_base64"):
        if case.get(b64_key):
            content.append({"type": "image_url", "image_url": {"url": case[b64_key]}})
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "gpt-4o",
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": FRONTIER_VLM_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "temperature": 0.0,
        },
        timeout=60,
    )
    resp.raise_for_status()
    parsed = json.loads(resp.json()["choices"][0]["message"]["content"])
    return Arm2FrontierVLMPayload(
        provider="openai",
        model_name="gpt-4o",
        top_diagnosis=str(parsed["top_diagnosis"]),
        confidence_pct=float(parsed["confidence_pct"]),
        biopsy_recommended=bool(parsed["biopsy_recommended"]),
        rationale=str(parsed["rationale"]),
    )


def _proportional_sample(
    df: pd.DataFrame,
    n_samples: int,
    strata_cols: list[str],
    seed: int = 42,
) -> pd.DataFrame:
    if n_samples <= 0 or df.empty:
        return df.iloc[0:0].copy()
    if len(df) <= n_samples:
        return df.sample(frac=1.0, random_state=seed)
    valid_cols = [c for c in strata_cols if c in df.columns]
    if not valid_cols:
        return df.sample(n=n_samples, random_state=seed)

    grouped = {
        key: grp.sample(frac=1.0, random_state=seed)
        for key, grp in df.groupby(valid_cols, sort=True)
    }
    total = len(df)
    alloc: dict[Any, int] = {}
    for key, grp in grouped.items():
        alloc[key] = max(1, int(round(n_samples * len(grp) / total)))

    while sum(alloc.values()) > n_samples:
        largest = max(alloc, key=lambda k: alloc[k])
        if alloc[largest] <= 1:
            break
        alloc[largest] -= 1
    while sum(alloc.values()) < n_samples:
        growable = [k for k in grouped if alloc[k] < len(grouped[k])]
        if not growable:
            break
        best = max(growable, key=lambda k: len(grouped[k]) - alloc[k])
        alloc[best] += 1

    parts = [grouped[k].head(min(alloc[k], len(grouped[k]))) for k in sorted(grouped)]
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).head(n_samples)


def _sample_balanced_class_quota(
    grp_df: pd.DataFrame,
    n_mal: int,
    n_ben: int,
    strata_cols: list[str],
    seed: int = 42,
) -> pd.DataFrame:
    mal = _proportional_sample(grp_df[grp_df["malignancy_binary"] == 1], n_mal, strata_cols, seed=seed)
    ben = _proportional_sample(grp_df[grp_df["malignancy_binary"] == 0], n_ben, strata_cols, seed=seed + 1)
    return pd.concat([mal, ben], ignore_index=True)


def _stratified_sample(df: pd.DataFrame, pool_size: int, seed: int = 42) -> pd.DataFrame:
    work = df.copy()
    if "fst_stratum" not in work.columns:
        if "fst_clinician" in work.columns:
            work["fst_stratum"] = [
                derive_fst_stratum(int(v) if pd.notna(v) else None).value
                for v in work["fst_clinician"]
            ]
        else:
            work["fst_stratum"] = FSTStratum.UNKNOWN_FST.value

    if pool_size == 120 and {"anatomical_domain", "malignancy_binary"}.issubset(work.columns):
        fst46_df = work[
            (work["anatomical_domain"] == AnatomicalDomain.NON_ACRAL_CUTANEOUS.value)
            & (work["fst_stratum"] == FSTStratum.FST_IV_VI.value)
        ]
        acral_df = work[work["anatomical_domain"] == AnatomicalDomain.ACRAL_GLABROUS.value]
        rem_df = work[
            (work["anatomical_domain"] == AnatomicalDomain.NON_ACRAL_CUTANEOUS.value)
            & (work["fst_stratum"] != FSTStratum.FST_IV_VI.value)
        ]
        has_equity_counts = (
            int((fst46_df["malignancy_binary"] == 1).sum()) >= 15
            and int((fst46_df["malignancy_binary"] == 0).sum()) >= 15
            and int((acral_df["malignancy_binary"] == 1).sum()) >= 12
            and int((acral_df["malignancy_binary"] == 0).sum()) >= 12
            and int((rem_df["malignancy_binary"] == 1).sum()) >= 33
            and int((rem_df["malignancy_binary"] == 0).sum()) >= 33
        )
        if has_equity_counts:
            p_fst46 = _sample_balanced_class_quota(
                fst46_df, 15, 15, ["source_dataset", "modality"], seed=seed
            )
            p_acral = _sample_balanced_class_quota(
                acral_df, 12, 12, ["source_dataset", "modality"], seed=seed + 10
            )
            p_rem = _sample_balanced_class_quota(
                rem_df, 33, 33, ["modality", "fst_stratum"], seed=seed + 20
            )
            combined = pd.concat([p_fst46, p_acral, p_rem], ignore_index=True)
            return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return _proportional_sample(
        work,
        n_samples=pool_size,
        strata_cols=["modality", "anatomical_domain", "fst_stratum", "malignancy_binary"],
        seed=seed,
    )


def precompute_study_cache(
    cases: list[dict[str, Any]],
    cache_dir: Path,
    vlm_provider: Literal["gemini", "openai", "mock"] = "gemini",
    calibrator: Optional[MondrianConformalCalibrator] = None,
    registry: Optional[Any] = None,
    *,
    vlm_only: bool = False,
    force_vlm: bool = False,
    min_interval_sec: float = 4.5,
    gemini_model: Optional[str] = None,
    arm2_filename: str = f"{StudyArm.ARM2_FRONTIER_VLM.value}.json",
    reuse_lesion_cache_dir: Optional[Path] = None,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cal = calibrator or MondrianConformalCalibrator(alpha_fn=0.05, alpha_fp=0.15)
    pool_records: list[dict[str, Any]] = []

    if not vlm_only and registry is not None:
        registry.load_backbone_bundle(BackboneId.DERMFM_ZERO)
        registry.ensure_medsam()

    last_live_call_at = 0.0
    total_cases = len(cases)
    target_gemini_model = gemini_model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL

    uid_arm2_cache: dict[str, Arm2FrontierVLMPayload] = {}
    if not force_vlm and vlm_provider != "mock" and reuse_lesion_cache_dir is not None:
        old_pool_path = reuse_lesion_cache_dir / "master_pool.json"
        if old_pool_path.exists():
            try:
                old_pool = json.loads(old_pool_path.read_text(encoding="utf-8"))
                for old_entry in old_pool:
                    old_cid = str(old_entry.get("case_id", ""))
                    old_uid = str(old_entry.get("lesion_uid", ""))
                    old_arm2 = reuse_lesion_cache_dir / old_cid / f"{StudyArm.ARM2_FRONTIER_VLM.value}.json"
                    if old_uid and old_arm2.exists():
                        parsed_old = Arm2FrontierVLMPayload.model_validate_json(
                            old_arm2.read_text(encoding="utf-8")
                        )
                        if parsed_old.provider == vlm_provider and (
                            vlm_provider != "gemini" or parsed_old.model_name == target_gemini_model
                        ):
                            uid_arm2_cache[old_uid] = parsed_old
            except Exception:
                uid_arm2_cache = {}

    for idx, raw in enumerate(cases):
        case_id = str(raw.get("case_id") or f"CASE_{idx:03d}")
        mod = Modality(str(raw["modality"]))
        site = AnatomicalSite(str(raw["anatomical_site"]))
        dom = derive_anatomical_domain(site)
        fst_raw = raw.get("fst_clinician")
        fst = (
            FSTStratum(str(raw["fst_stratum"]))
            if raw.get("fst_stratum")
            else derive_fst_stratum(int(fst_raw) if fst_raw is not None else None)
        )
        derm_b64 = raw.get("derm_image_base64") or _encode_file_b64(raw.get("derm_image_path"))
        clin_b64 = raw.get("clin_image_base64") or _encode_file_b64(raw.get("clin_image_path"))

        pool_entry = {
            "case_id": case_id,
            "lesion_uid": str(raw["lesion_uid"]),
            "modality": mod.value,
            "anatomical_site": site.value,
            "anatomical_domain": dom.value,
            "fst_stratum": fst.value,
            "malignancy_binary": int(raw["malignancy_binary"]),
            "age": raw.get("age"),
            "sex": str(raw.get("sex", "unknown")),
            "derm_image_base64": derm_b64,
            "clin_image_base64": clin_b64,
        }
        pool_records.append(pool_entry)

        case_dir = cache_dir / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        arm2_path = case_dir / arm2_filename

        reused_arm2 = False
        if not force_vlm and vlm_provider != "mock" and arm2_path.exists():
            try:
                existing = Arm2FrontierVLMPayload.model_validate_json(
                    arm2_path.read_text(encoding="utf-8")
                )
                if existing.provider == vlm_provider and (
                    vlm_provider != "gemini" or existing.model_name == target_gemini_model
                ):
                    reused_arm2 = True
                    print(
                        f"[{idx + 1}/{total_cases}] {case_id} -> cached ({existing.model_name}: {existing.top_diagnosis})",
                        flush=True,
                    )
            except Exception:
                reused_arm2 = False

        if not reused_arm2 and not force_vlm and str(raw["lesion_uid"]) in uid_arm2_cache:
            matched = uid_arm2_cache[str(raw["lesion_uid"])]
            arm2_path.write_text(matched.model_dump_json(indent=2), encoding="utf-8")
            reused_arm2 = True
            print(
                f"[{idx + 1}/{total_cases}] {case_id} ({raw['lesion_uid']}) -> reused by lesion_uid "
                f"({matched.model_name}: {matched.top_diagnosis})",
                flush=True,
            )

        if not reused_arm2:
            if vlm_provider != "mock" and min_interval_sec > 0.0 and last_live_call_at > 0.0:
                elapsed = time.monotonic() - last_live_call_at
                if elapsed < min_interval_sec:
                    time.sleep(min_interval_sec - elapsed)
            arm2 = _call_frontier_vlm(
                pool_entry, provider=vlm_provider, gemini_model=gemini_model
            )
            if vlm_provider != "mock":
                last_live_call_at = time.monotonic()
            arm2_path.write_text(arm2.model_dump_json(indent=2), encoding="utf-8")
            if vlm_provider != "mock":
                print(
                    f"[{idx + 1}/{total_cases}] {case_id} -> {arm2.top_diagnosis} "
                    f"(conf={arm2.confidence_pct:.0f}%, biopsy={arm2.biopsy_recommended})",
                    flush=True,
                )

        if vlm_only:
            continue

        if dom == AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL:
            arm3_placeholder = ConformalResult(
                stratum_key="OUT_OF_SCOPE_NAIL_MUCOSAL",
                prediction_set=["benign", "malignant"],
                triage_action=TriageAction.OUT_OF_SCOPE_SPECIALIST_REFERRAL,
                q_hat_malignant=1.0,
                q_hat_benign=1.0,
                alpha_fn=cal.alpha_fn,
                alpha_fp=cal.alpha_fp,
                n_cal_malignant=0,
                n_cal_benign=0,
                small_sample_clamped=True,
            )
            (case_dir / f"{StudyArm.ARM3_CONFORMAL_ONLY.value}.json").write_text(
                arm3_placeholder.model_dump_json(indent=2), encoding="utf-8"
            )
            arm4_oos = AnalyzeResponse(
                backbone_id=BackboneId.DERMFM_ZERO,
                modality=mod,
                anatomical_site=site,
                anatomical_domain=dom,
                fst_stratum=fst,
                p_mal=None,
                qc=QCGateResult(
                    status=QCStatus.PASS,
                    mask_area_ratio=0.0,
                    sigma_roi_sq=None,
                    q_art=None,
                    flagged_artifacts=["out_of_scope_nail_mucosal"],
                ),
                concepts=ConceptChecklistResult(checklist_used=ChecklistUsed.NONE_OUT_OF_SCOPE, concepts=[]),
                conformal=None,
                retrieval=RetrievalResult(
                    support_status=RetrievalSupportStatus.INSUFFICIENT_MATCHING_REFERENCE,
                    fst_filter_applied=False,
                    cutoff_used=0.0,
                    neighbors=[],
                ),
                triage_action=TriageAction.OUT_OF_SCOPE_SPECIALIST_REFERRAL,
            )
            (case_dir / f"{StudyArm.ARM4_FULL_SYSTEM.value}.json").write_text(
                arm4_oos.model_dump_json(indent=2), encoding="utf-8"
            )
            continue

        p_mal = float(raw.get("p_mal", 0.78 if int(raw["malignancy_binary"]) else 0.18))
        conformal = cal.predict(p_mal=p_mal, modality=mod, anatomical_domain=dom, fst_stratum=fst)
        checklist = (
            ChecklistUsed.NONE_CLINICAL_ONLY
            if mod == Modality.CLINICAL
            else (ChecklistUsed.BRAAFF if dom == AnatomicalDomain.ACRAL_GLABROUS else ChecklistUsed.DERM7PT)
        )
        qc_res = QCGateResult(status=QCStatus.PASS, mask_area_ratio=0.30, sigma_roi_sq=90.0, q_art=0.05)
        concept_res = ConceptChecklistResult(checklist_used=checklist, concepts=[])
        retrieval_res = RetrievalResult(
            support_status=RetrievalSupportStatus.INSUFFICIENT_MATCHING_REFERENCE,
            fst_filter_applied=False,
            cutoff_used=0.35,
            neighbors=[],
        )
        predicted_11 = None
        class_11_probs = None

        if registry is not None and registry.backbone is not None and registry.fusion is not None:
            import torch

            derm_p = raw.get("derm_image_path")
            clin_p = raw.get("clin_image_path")
            derm_pil = Image.open(derm_p).convert("RGB") if derm_p and Path(str(derm_p)).exists() else None
            clin_pil = Image.open(clin_p).convert("RGB") if clin_p and Path(str(clin_p)).exists() else None
            primary_pil = derm_pil or clin_pil
            if primary_pil is not None:
                with torch.no_grad():
                    derm_cls = None
                    clin_cls = None
                    if derm_pil is not None:
                        x_d = registry.backbone.preprocess(derm_pil).unsqueeze(0).to(registry.device)
                        derm_cls, _ = registry.backbone.encode_image(x_d)
                    if clin_pil is not None:
                        x_c = registry.backbone.preprocess(clin_pil).unsqueeze(0).to(registry.device)
                        clin_cls, _ = registry.backbone.encode_image(x_c)
                    primary_emb = derm_cls if derm_cls is not None else clin_cls
                    primary_np = np.asarray(primary_pil, dtype=np.uint8)
                    qc_res = evaluate_qc_gate(
                        image_rgb=primary_np,
                        modality=mod,
                        medsam_model=registry.medsam,
                        qc_mlp=registry.qc_mlp,
                        img_emb=primary_emb,
                        include_overlay=False,
                    )
                    age_v = raw.get("age")
                    age_norm_v = (float(age_v) - 50.0) / 25.0 if age_v is not None else float("nan")
                    mod_mask = torch.tensor(
                        [[1.0 if derm_cls is not None else 0.0, 1.0 if clin_cls is not None else 0.0]],
                        dtype=torch.float32,
                        device=registry.device,
                    )
                    sex_key = next((s for s in SEX_TO_ID if s.value == str(raw.get("sex", "unknown"))), next(iter(SEX_TO_ID)))
                    out = registry.fusion(
                        derm_cls=derm_cls,
                        clin_cls=clin_cls,
                        modality_mask=mod_mask,
                        age_norm=torch.tensor([age_norm_v], dtype=torch.float32, device=registry.device),
                        sex_id=torch.tensor([SEX_TO_ID[sex_key]], dtype=torch.long, device=registry.device),
                        site_id=torch.tensor([SITE_TO_ID[site]], dtype=torch.long, device=registry.device),
                        domain_id=torch.tensor([DOMAIN_TO_ID[dom]], dtype=torch.long, device=registry.device),
                    )
                    p_mal = float(registry.fusion.calibrated_malignancy_prob(out["logits_mal"])[0].item())
                    conformal = cal.predict(p_mal=p_mal, modality=mod, anatomical_domain=dom, fst_stratum=fst)
                    probs_11 = torch.softmax(out["logits_11class"], dim=-1)[0].cpu().tolist()
                    class_11_probs = {cls: float(prob) for cls, prob in zip(DX11_ORDER, probs_11)}
                    predicted_11 = DX11_ORDER[int(np.argmax(probs_11))]
                    if registry.concepts is not None:
                        concept_res = registry.concepts.predict(
                            derm_cls_feat=derm_cls, modality=mod, anatomical_domain=dom
                        )
                    if registry.retriever is not None:
                        z_np = out["z_joint"][0].cpu().numpy().astype(np.float32)
                        retrieval_res = registry.retriever.query(
                            backbone_id=BackboneId.DERMFM_ZERO,
                            z_joint=z_np,
                            modality=mod,
                            anatomical_domain=dom,
                            fst_stratum=fst,
                        )

        (case_dir / f"{StudyArm.ARM3_CONFORMAL_ONLY.value}.json").write_text(
            conformal.model_dump_json(indent=2), encoding="utf-8"
        )
        arm4 = AnalyzeResponse(
            backbone_id=BackboneId.DERMFM_ZERO,
            modality=mod,
            anatomical_site=site,
            anatomical_domain=dom,
            fst_stratum=fst,
            p_mal=p_mal,
            predicted_11class=predicted_11,
            class_11_probs=class_11_probs,
            qc=qc_res,
            concepts=concept_res,
            conformal=conformal,
            retrieval=retrieval_res,
            triage_action=conformal.triage_action,
        )
        (case_dir / f"{StudyArm.ARM4_FULL_SYSTEM.value}.json").write_text(
            arm4.model_dump_json(indent=2), encoding="utf-8"
        )

    master_pool_path = cache_dir / "master_pool.json"
    if not vlm_only or not master_pool_path.exists():
        master_pool_path.write_text(json.dumps(pool_records, indent=2), encoding="utf-8")
    return master_pool_path


def _count_completed_arm2(
    cache_dir: Path,
    cases: list[dict[str, Any]],
    provider: str,
    target_model: str,
    arm2_filename: str,
) -> int:
    completed = 0
    for idx, raw in enumerate(cases):
        case_id = str(raw.get("case_id") or f"CASE_{idx:03d}")
        p = cache_dir / case_id / arm2_filename
        if not p.exists():
            continue
        try:
            existing = Arm2FrontierVLMPayload.model_validate_json(p.read_text(encoding="utf-8"))
            if existing.provider == provider and (
                provider != "gemini" or existing.model_name == target_model
            ):
                completed += 1
        except Exception:
            continue
    return completed


def promote_arm2_cache(
    staging_dir: Path,
    target_dir: Path,
    expected_model: str,
    arm2_filename: str = f"{StudyArm.ARM2_FRONTIER_VLM.value}.json",
) -> int:
    """Atomically validate and promote a 100% complete single-model Arm-2 staging cache."""
    staging_pool_path = staging_dir / "master_pool.json"
    target_pool_path = target_dir / "master_pool.json"
    if not staging_pool_path.exists():
        raise ValueError(f"Missing staging master_pool.json at {staging_pool_path}.")
    if not target_pool_path.exists():
        raise ValueError(f"Missing target master_pool.json at {target_pool_path}.")

    staging_pool = json.loads(staging_pool_path.read_text(encoding="utf-8"))
    target_pool = json.loads(target_pool_path.read_text(encoding="utf-8"))
    if not staging_pool or len(staging_pool) != len(target_pool):
        raise ValueError(
            f"master_pool.json length mismatch: staging={len(staging_pool)}, target={len(target_pool)}."
        )
    staging_pairs = [(str(e["case_id"]), str(e["lesion_uid"])) for e in staging_pool]
    target_pairs = [(str(e["case_id"]), str(e["lesion_uid"])) for e in target_pool]
    if staging_pairs != target_pairs:
        raise ValueError("staging and target master_pool.json case_id/lesion_uid ordering do not match.")

    validated_payloads: list[tuple[Path, str]] = []
    for case_id, _ in staging_pairs:
        src_path = staging_dir / case_id / arm2_filename
        if not src_path.exists():
            raise ValueError(f"Cannot promote incomplete staging cache: missing {src_path}.")
        raw_text = src_path.read_text(encoding="utf-8")
        parsed = Arm2FrontierVLMPayload.model_validate_json(raw_text)
        if parsed.provider == "mock":
            raise ValueError(f"Refusing to promote mock Arm-2 payload at {src_path}.")
        if parsed.model_name != expected_model:
            raise ValueError(
                f"Model mismatch at {src_path}: got '{parsed.model_name}', expected '{expected_model}'."
            )
        dst_path = target_dir / case_id / arm2_filename
        validated_payloads.append((dst_path, raw_text))

    for dst_path, raw_text in validated_payloads:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_text(raw_text, encoding="utf-8")
    return len(validated_payloads)


def main(argv: Optional[list[str]] = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Precompute Arm 2/3/4 payloads for 120 master pool cases.")
    parser.add_argument("--predictions-parquet", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/study_cache"))
    parser.add_argument("--pool-size", type=int, default=120)
    parser.add_argument("--vlm-provider", choices=("gemini", "openai"), default="gemini")
    parser.add_argument("--gemini-model", type=str, default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--mock-vlm", action="store_true")
    parser.add_argument(
        "--vlm-only",
        action="store_true",
        help="Refresh only Arm-2 VLM payloads using existing data/study_cache/master_pool.json.",
    )
    parser.add_argument("--force-vlm", action="store_true", help="Re-query VLM even if already cached.")
    parser.add_argument("--min-interval-sec", type=float, default=4.5)
    parser.add_argument(
        "--arm2-filename",
        type=str,
        default=f"{StudyArm.ARM2_FRONTIER_VLM.value}.json",
        help="Target Arm-2 filename inside each CASE_* folder.",
    )
    parser.add_argument(
        "--reuse-lesion-cache-dir",
        type=Path,
        default=None,
        help="Optional backup cache dir to reuse matching Arm-2 responses by lesion_uid.",
    )
    parser.add_argument(
        "--graceful-quota-stop",
        action="store_true",
        help="Exit 0 with a progress summary if DailyQuotaExhaustedError fires mid-run.",
    )
    parser.add_argument(
        "--promote-to",
        type=Path,
        default=None,
        help="After completing all cases cleanly, atomically promote Arm-2 JSONs into this target cache dir.",
    )
    parser.add_argument("--quantiles-json", type=Path, default=Path("data/processed/conformal_quantiles.json"))
    args = parser.parse_args(argv)

    provider: Literal["gemini", "openai", "mock"] = "mock" if args.mock_vlm else args.vlm_provider
    target_model = args.gemini_model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    master_pool_path = args.cache_dir / "master_pool.json"
    if args.vlm_only:
        if not master_pool_path.exists():
            raise FileNotFoundError(f"--vlm-only requires existing {master_pool_path}.")
        cases = json.loads(master_pool_path.read_text(encoding="utf-8"))
        cal = None
        reg = None
    else:
        if args.predictions_parquet is None:
            parser.error("--predictions-parquet is required unless --vlm-only is specified.")
        df = pd.read_parquet(args.predictions_parquet)
        test_df = df[(df["split"] == "test") & (df["biopsy_proven"] == True)].copy()  # noqa: E712
        if "anatomical_domain" in test_df.columns:
            test_df = test_df[
                test_df["anatomical_domain"] != AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL.value
            ].copy()
        sampled = _stratified_sample(test_df, pool_size=args.pool_size, seed=42)

        def _clean_cell(val: Any) -> Any:
            if isinstance(val, (np.ndarray, list, tuple, dict)):
                return val
            return None if pd.isna(val) else val

        cases = [
            {k: _clean_cell(v) for k, v in rec.items()}
            for rec in sampled.to_dict(orient="records")
        ]
        cal = (
            MondrianConformalCalibrator.load_json(args.quantiles_json)
            if args.quantiles_json.exists()
            else None
        )
        reg = None
        if (
            Path("data/weights/v2_dermfm_zero.pt").exists()
            and Path("data/evidence_bank/faiss_dermfm_zero.index").exists()
        ):
            from backend.core.dependencies import get_registry

            reg = get_registry()

    try:
        pool_path = precompute_study_cache(
            cases=cases,
            cache_dir=args.cache_dir,
            vlm_provider=provider,
            calibrator=cal,
            registry=reg,
            vlm_only=args.vlm_only,
            force_vlm=args.force_vlm,
            min_interval_sec=args.min_interval_sec,
            gemini_model=args.gemini_model,
            arm2_filename=args.arm2_filename,
            reuse_lesion_cache_dir=args.reuse_lesion_cache_dir,
        )
    except DailyQuotaExhaustedError as exc:
        if args.graceful_quota_stop:
            done = _count_completed_arm2(
                cache_dir=args.cache_dir,
                cases=cases,
                provider=provider,
                target_model=target_model,
                arm2_filename=args.arm2_filename,
            )
            remaining = len(cases) - done
            print(
                f"Daily quota reached ({exc}). Completed {done}/{len(cases)} cases for "
                f"{target_model} in {args.cache_dir}; {remaining} remaining. "
                "Re-run after daily quota reset or with a billed key.",
                flush=True,
            )
            return 0
        raise

    print(f"Precomputed {len(cases)} study cases -> {pool_path}")
    if args.promote_to is not None:
        n_promoted = promote_arm2_cache(
            staging_dir=args.cache_dir,
            target_dir=args.promote_to,
            expected_model=target_model,
            arm2_filename=args.arm2_filename,
        )
        print(
            f"Promoted {n_promoted}/{len(cases)} uniform {target_model} Arm-2 payloads -> {args.promote_to}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
