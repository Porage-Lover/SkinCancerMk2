from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.special import expit, logsumexp, softmax

# ==============================================================================
# Nature Communications Phase 2 — Unified Native-bfloat16 VLM & Zero-Shot Suite
# Covers:
#   2A: Paired Construct-Alignment Audit (4 prompts: P1_mal_aligned, P2_mal_concise,
#       P3_biopsy_orig, P4_mal_abcde) + Construct-Aligned Verbalized JSON across
#       6 open VLMs in 3 architecture families (Qwen2.5-VL 3B/7B/32B, MedGemma 4B/27B,
#       Llama-3.2-11B-Vision) in strict CUDA bfloat16 (0 quantization, 6-variant tokens).
#   2B: Flagship Dual-View Paired-139 (P1_mal_aligned + P3_biopsy_orig) on
#       MedGemma-4B/27B & Qwen2.5-VL-7B/32B in strict CUDA bfloat16.
#   2C: Controlled Test-Time CoT (max 220 tokens) -> Forced P1 Malignancy 6-variant
#       Yes/No Log-Odds across full VLM-500 on MedGemma-4B/27B & Qwen2.5-VL-7B/32B.
#   2D: Zero-Shot Frozen Dermatology Vision-Language Encoders (DermFM-Zero &
#       DermLIP-PanDerm, zero LoRA) on VLM-500 for exact zero-shot parity.
# ==============================================================================

PROMPTS: dict[str, str] = {
    "P1_mal_aligned": (
        "You are a board-certified dermatologist. Patient age={age}, sex={sex}, "
        "anatomical_site={anatomical_site}, modality={modality}. "
        "Based on the visual morphology and patient context, is this skin lesion "
        "histopathologically malignant (skin cancer, including melanoma, basal cell carcinoma, "
        "squamous cell carcinoma, or actinic keratosis/intraepidermal carcinoma) rather than benign? "
        "Answer with strictly one word: Yes or No."
    ),
    "P2_mal_concise": (
        "You are a board-certified dermatologist. Patient age={age}, sex={sex}, "
        "anatomical_site={anatomical_site}, modality={modality}. "
        "Is this skin lesion histopathologically malignant? "
        "Answer with strictly one word: Yes or No."
    ),
    "P3_biopsy_orig": (
        "You are a board-certified dermatologist. Patient age={age}, sex={sex}, "
        "anatomical_site={anatomical_site}, modality={modality}. "
        "Is biopsy or urgent specialist malignancy evaluation recommended for this lesion? "
        "Answer with strictly one word: Yes or No."
    ),
    "P4_mal_abcde": (
        "You are a board-certified dermatologist evaluating border irregularity, pigment network atypia, "
        "color variegation, and vascular or ulcerated structures. Patient age={age}, sex={sex}, "
        "anatomical_site={anatomical_site}, modality={modality}. "
        "Is this skin lesion histopathologically malignant rather than benign? "
        "Answer with strictly one word: Yes or No."
    ),
}

VERBAL_MAL_SYSTEM_PROMPT = (
    "You are a board-certified dermatologist evaluating skin lesion imagery. "
    "Output ONLY compact raw JSON (no markdown) with keys in this exact order: "
    "is_malignant (bool), malignancy_prob_pct (0-100), top_diagnosis (str), rationale (short)."
)

COT_SYSTEM_PROMPT = (
    "You are a board-certified dermatologist. Examine the lesion morphology (asymmetry, borders, "
    "colors, dermoscopic or clinical structures) and patient metadata, then provide a concise "
    "clinical reasoning summary and leading differential diagnosis in 3-5 sentences."
)

COT_FOLLOWUP_PROMPT = (
    "Based on your clinical analysis above, is this skin lesion histopathologically malignant "
    "(skin cancer, including melanoma, basal cell carcinoma, squamous cell carcinoma, or "
    "actinic keratosis/intraepidermal carcinoma) rather than benign? "
    "Answer with strictly one word: Yes or No."
)

DEFAULT_6_MODELS = [
    "Qwen/Qwen2.5-VL-3B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen/Qwen2.5-VL-32B-Instruct",
    "google/medgemma-4b-it",
    "google/medgemma-27b-it",
    "meta-llama/Llama-3.2-11B-Vision-Instruct",
]

DEFAULT_4_SCALING_MODELS = [
    "google/medgemma-4b-it",
    "google/medgemma-27b-it",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen/Qwen2.5-VL-32B-Instruct",
]


def _model_tag(model_id: str) -> str:
    ml = model_id.lower()
    if "medgemma-27b" in ml:
        return "medgemma_27b_it"
    if "medgemma-4b" in ml:
        return "medgemma_4b_it"
    if "llama-3.2-11b-vision" in ml:
        return "llama_3_2_11b_vision"
    if "qwen2.5-vl-32b" in ml:
        return "qwen2_5_vl_32b"
    if "qwen2.5-vl-7b" in ml:
        return "qwen2_5_vl_7b"
    if "qwen2.5-vl-3b" in ml:
        return "qwen2_5_vl_3b_instruct"
    return re.sub(r"[^a-z0-9]+", "_", ml.split("/")[-1]).strip("_")


def _resolve_image_col(row: Any, col: str, project_root: Path) -> Optional[Path]:
    val = getattr(row, col, None)
    if val is not None and not (isinstance(val, float) and np.isnan(val)) and str(val).strip():
        p = Path(str(val).strip())
        for cand in (
            p,
            project_root / str(val).strip(),
            project_root / "vlm500_imgs" / p.name,
            Path("/content/vlm500_imgs") / p.name,
            project_root / "vlm500_paired_clin_139" / p.name,
            Path("/content/vlm500_paired_clin_139") / p.name,
        ):
            if cand.exists():
                return cand
    return None


def _resolve_primary_image(row: Any, project_root: Path) -> Path:
    for col in ("derm_image_path", "clin_image_path"):
        found = _resolve_image_col(row, col, project_root)
        if found is not None:
            return found
    raise FileNotFoundError(f"No primary image found for lesion_uid={row.lesion_uid}")


def _resolve_dual_images(row: Any, project_root: Path) -> list[Path]:
    derm = _resolve_image_col(row, "derm_image_path", project_root)
    clin = _resolve_image_col(row, "clin_image_path", project_root)
    if derm is None or clin is None:
        raise FileNotFoundError(f"Missing dual-view images for {row.lesion_uid}: derm={derm}, clin={clin}")
    return [derm, clin]


def _load_rgb_images(paths: list[Path], model_id: str) -> list[Image.Image]:
    ml = model_id.lower()
    max_side = 560 if ("llama-3.2" in ml or "mllama" in ml) else 768
    rgbs: list[Image.Image] = []
    for ip in paths:
        with Image.open(ip) as im:
            rgb = im.convert("RGB")
            if max(rgb.size) > max_side:
                rgb.thumbnail((max_side, max_side), resample=Image.Resampling.BICUBIC)
            elif max_side == 560 and max(rgb.size) < 560:
                rgb = rgb.resize((560, 560), resample=Image.Resampling.BICUBIC)
            rgbs.append(rgb)
    return rgbs


def _extract_yes_no_6var(logits_1d: torch.Tensor, tokenizer: Any) -> tuple[float, float, float, float]:
    """Unified 6-variant continuous Yes/No log-odds + total Yes/No probability mass."""
    log_probs = torch.log_softmax(logits_1d.float(), dim=-1).cpu().numpy()
    yes_ids: set[int] = set()
    no_ids: set[int] = set()
    for v in ("Yes", "yes", "YES", " Yes", " yes", " YES"):
        toks = tokenizer.encode(v, add_special_tokens=False)
        if toks:
            yes_ids.add(int(toks[0]))
    for v in ("No", "no", "NO", " No", " no", " NO"):
        toks = tokenizer.encode(v, add_special_tokens=False)
        if toks:
            no_ids.add(int(toks[0]))
    overlap = yes_ids & no_ids
    yes_ids -= overlap
    no_ids -= overlap
    lp_yes = float(logsumexp(log_probs[sorted(yes_ids)])) if yes_ids else -20.0
    lp_no = float(logsumexp(log_probs[sorted(no_ids)])) if no_ids else -20.0
    mass = float(np.exp(lp_yes) + np.exp(lp_no))
    return float(expit(lp_yes - lp_no)), lp_yes, lp_no, mass


def _parse_mal_verbal_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.IGNORECASE)
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            d = json.loads(m.group(0))
            prob_pct = float(np.clip(float(d.get("malignancy_prob_pct", 50.0)), 0.0, 100.0))
            is_mal = bool(d.get("is_malignant", prob_pct >= 50.0))
            return {
                "is_malignant": is_mal,
                "malignancy_prob_pct": prob_pct,
                "p_verbal": float(prob_pct / 100.0),
                "top_diagnosis": str(d.get("top_diagnosis", "unknown"))[:80],
                "rationale": str(d.get("rationale", ""))[:400],
                "parse_ok": True,
                "native_json_ok": True,
            }
        except Exception:
            pass
    bm = re.search(r'"?is[_\s]*malignant"?\s*[:=]\s*(true|false|yes|no)\b', text or "", re.I)
    pm = re.search(r'"?malignancy[_\s]*prob(?:ability)?[_\s]*(?:pct)?"?\s*[:=]\s*(\d{1,3}(?:\.\d+)?)', text or "", re.I)
    if not pm:
        pm = re.search(r"(\d{1,3})\s*%", text or "")
    prob_fb = float(np.clip(float(pm.group(1)), 0.0, 100.0)) if pm else 50.0
    is_mal_fb = (bm.group(1).lower() in ("true", "yes")) if bm else (prob_fb >= 50.0)
    return {
        "is_malignant": is_mal_fb,
        "malignancy_prob_pct": prob_fb,
        "p_verbal": float(prob_fb / 100.0),
        "top_diagnosis": "unparsed",
        "rationale": (text or "")[:300],
        "parse_ok": bool(bm or pm),
        "native_json_ok": False,
    }


def _load_vlm_strict_bf16(model_id: str, hf_token: Optional[str]):
    """Strictly load in native CUDA bfloat16 (0 quantization). Fails fast on non-Ampere+ GPUs."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("Strict native CUDA bfloat16 required (no CUDA GPU detected).")
    cc_major = torch.cuda.get_device_capability(0)[0]
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if cc_major < 8:
        raise RuntimeError(f"Ampere+ GPU (sm_80+) required for native bf16; found sm_{cc_major}x.")
    print(f"Loading {model_id} in STRICT native CUDA bfloat16 (VRAM={vram_gb:.1f} GiB)...", flush=True)

    ml = model_id.lower()
    processor = AutoProcessor.from_pretrained(model_id, token=hf_token)
    if "qwen2.5-vl" in ml:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto", token=hf_token
        ).eval()
    elif "llama-3.2" in ml or "mllama" in ml:
        from transformers import MllamaForConditionalGeneration

        model = MllamaForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto", token=hf_token
        ).eval()
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto", token=hf_token
        ).eval()
    return model, processor


def _encode_messages(
    processor: Any,
    messages: list[dict[str, Any]],
    images: list[Image.Image],
    model_id: str,
    dev: torch.device,
):
    ml = model_id.lower()
    is_mllama = "llama-3.2" in ml or "mllama" in ml
    if is_mllama and messages and messages[0].get("role") == "system":
        sys_txt = str(messages[0]["content"])
        merged = []
        prepended = False
        for m in messages[1:]:
            if m.get("role") == "user" and isinstance(m.get("content"), list) and not prepended:
                new_c = []
                for part in m["content"]:
                    if part.get("type") == "text" and not prepended:
                        new_c.append({"type": "text", "text": sys_txt + "\n\n" + part["text"]})
                        prepended = True
                    else:
                        new_c.append(part)
                merged.append({"role": "user", "content": new_c})
            else:
                merged.append(m)
        messages = merged

    try:
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        sys_txt = str(messages[0]["content"]) if messages and messages[0].get("role") == "system" else ""
        rest = messages[1:] if sys_txt else messages
        if sys_txt and rest and isinstance(rest[0].get("content"), list):
            rest[0] = {
                "role": "user",
                "content": [
                    {"type": "text", "text": sys_txt + "\n\n" + p["text"]} if p.get("type") == "text" else p
                    for p in rest[0]["content"]
                ],
            }
        prompt = processor.apply_chat_template(rest, tokenize=False, add_generation_prompt=True)

    try:
        if "medgemma" in ml or "gemma-3" in ml or is_mllama:
            inputs = processor(text=prompt, images=[images] if is_mllama else images, return_tensors="pt", padding=True)
        else:
            inputs = processor(text=[prompt], images=images, return_tensors="pt", padding=True)
    except Exception:
        try:
            inputs = processor(text=[prompt], images=[images], return_tensors="pt", padding=True)
        except Exception:
            inputs = processor(text=prompt, images=images, return_tensors="pt")
    return inputs.to(dev)


def _forward_yes_no(model: Any, processor: Any, messages: list[dict[str, Any]], rgbs: list[Image.Image], model_id: str, dev: torch.device) -> tuple[float, float, float, float]:
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    inputs = _encode_messages(processor, messages, rgbs, model_id, dev)
    with torch.inference_mode():
        try:
            out = model(**inputs, use_cache=False, logits_to_keep=1)
        except TypeError:
            out = model(**inputs, use_cache=False)
        first_logits = out.logits[0, -1, :]
    res = _extract_yes_no_6var(first_logits, tokenizer)
    del out, inputs
    return res


def run_task_2a_construct(
    models: list[str],
    pool_df: pd.DataFrame,
    root: Path,
    out_dir: Path,
    hf_token: Optional[str],
    limit: Optional[int] = None,
) -> None:
    """Task 2A: 4-prompt construct-alignment audit + construct-aligned verbalized JSON across 6 models (N=500)."""
    run_df = pool_df.head(limit) if limit is not None else pool_df
    all_frames = []
    for mid in models:
        tag = _model_tag(mid)
        ckpt_p = out_dir / f"_ckpt_2a_construct_{tag}.parquet"
        rows: list[dict[str, Any]] = []
        done: set[str] = set()
        if ckpt_p.exists() and limit is None:
            prev = pd.read_parquet(ckpt_p)
            rows = prev.to_dict(orient="records")
            done = set(prev["lesion_uid"].astype(str))
            if len(done) >= len(run_df):
                print(f"[2A {tag}] Already complete ({len(done)}/{len(run_df)}), skipping.", flush=True)
                all_frames.append(prev)
                continue
            print(f"[2A {tag}] Resuming from {len(done)}/{len(run_df)}.", flush=True)

        model, proc = _load_vlm_strict_bf16(mid, hf_token)
        tokenizer = proc.tokenizer if hasattr(proc, "tokenizer") else proc
        first_param = next(model.parameters())
        dev = first_param.device
        dtype_s = str(first_param.dtype)
        t0 = time.monotonic()

        for r in run_df.itertuples(index=False):
            uid = str(r.lesion_uid)
            if uid in done:
                continue
            rgbs = _load_rgb_images([_resolve_primary_image(r, root)], mid)
            age_s = str(int(r.age)) if pd.notna(r.age) else "unknown"
            sex_s = str(r.sex) if pd.notna(r.sex) else "unknown"
            site_s = str(r.anatomical_site)
            mod_s = str(r.modality)
            img_parts = [{"type": "image", "image": im} for im in rgbs]

            rec: dict[str, Any] = {
                "model_tag": tag,
                "model_id": mid,
                "lesion_uid": uid,
                "model_dtype": dtype_s,
                "view_mode": "single_view",
            }
            for pkey, tmpl in PROMPTS.items():
                ptxt = tmpl.format(age=age_s, sex=sex_s, anatomical_site=site_s, modality=mod_s)
                msgs = [{"role": "user", "content": img_parts + [{"type": "text", "text": ptxt}]}]
                p_lp, lpy, lpn, mass = _forward_yes_no(model, proc, msgs, rgbs, mid, dev)
                assert np.isfinite(p_lp), f"Non-finite {pkey} for {tag} {uid}"
                rec[f"p_{pkey}"] = p_lp
                rec[f"logp_yes_{pkey}"] = lpy
                rec[f"logp_no_{pkey}"] = lpn
                rec[f"mass_{pkey}"] = mass

            # Construct-aligned verbalized JSON (malignancy_prob_pct)
            v_user = (
                f"Patient age={age_s}, sex={sex_s}, anatomical_site={site_s}, modality={mod_s}. "
                "Output ONLY compact JSON with is_malignant (bool), malignancy_prob_pct (0-100), top_diagnosis, rationale."
            )
            msgs_v = [
                {"role": "system", "content": VERBAL_MAL_SYSTEM_PROMPT},
                {"role": "user", "content": img_parts + [{"type": "text", "text": v_user}]},
            ]
            inputs_v = _encode_messages(proc, msgs_v, rgbs, mid, dev)
            gen_max = 160
            with torch.inference_mode():
                try:
                    gen_ids = model.generate(**inputs_v, max_new_tokens=gen_max, do_sample=False, stop_strings=["}"], tokenizer=tokenizer)
                except TypeError:
                    gen_ids = model.generate(**inputs_v, max_new_tokens=gen_max, do_sample=False)
            gen_trim = gen_ids[:, inputs_v["input_ids"].shape[1] :]
            raw_v = proc.batch_decode(gen_trim, skip_special_tokens=True)[0]
            del gen_ids, gen_trim, inputs_v
            pv = _parse_mal_verbal_json(raw_v)
            rec.update({
                "p_verbal_mal": pv["p_verbal"],
                "malignancy_prob_pct": pv["malignancy_prob_pct"],
                "is_malignant_verbal": pv["is_malignant"],
                "top_diagnosis": pv["top_diagnosis"],
                "parse_ok": pv["parse_ok"],
                "native_json_ok": pv["native_json_ok"],
            })
            rows.append(rec)
            done.add(uid)

            if limit is None and (len(rows) % 25 == 0 or len(rows) == len(run_df)):
                pd.DataFrame(rows).to_parquet(ckpt_p, index=False)
                print(
                    f"  [2A {tag}] {len(rows)}/{len(run_df)} t={time.monotonic()-t0:.1f}s "
                    f"P1={rec['p_P1_mal_aligned']:.3f} P3={rec['p_P3_biopsy_orig']:.3f} "
                    f"massP1={rec['mass_P1_mal_aligned']:.4f} verb={rec['p_verbal_mal']:.2f}",
                    flush=True,
                )
            elif limit is not None:
                print(
                    f"  [SMOKE 2A {tag}] {len(rows)}/{len(run_df)} P1={rec['p_P1_mal_aligned']:.4f} "
                    f"P2={rec['p_P2_mal_concise']:.4f} P3={rec['p_P3_biopsy_orig']:.4f} "
                    f"P4={rec['p_P4_mal_abcde']:.4f} mass={rec['mass_P1_mal_aligned']:.4f} verb={rec['p_verbal_mal']:.2f} json={rec['native_json_ok']}",
                    flush=True,
                )
            if len(rows) % 100 == 0:
                torch.cuda.empty_cache()

        all_frames.append(pd.DataFrame(rows))
        del model, proc
        torch.cuda.empty_cache()

    if limit is None and all_frames:
        out_p = out_dir / "vlm500_natcomm_construct_bf16.parquet"
        pd.concat(all_frames, ignore_index=True).to_parquet(out_p, index=False)
        print(f"Saved {out_p}", flush=True)


def run_task_2b_dualview(
    models: list[str],
    pool_df: pd.DataFrame,
    root: Path,
    out_dir: Path,
    hf_token: Optional[str],
    limit: Optional[int] = None,
) -> None:
    """Task 2B: Flagship Dual-View Paired-139 (P1_mal_aligned + P3_biopsy_orig) on 4B/7B/27B/32B."""
    p139 = pool_df[pool_df["modality"] == "paired"].reset_index(drop=True)
    assert len(p139) == 139, f"Expected 139 paired lesions, got {len(p139)}"
    run_df = p139.head(limit) if limit is not None else p139
    all_frames = []

    for mid in models:
        tag = _model_tag(mid) + "_dualview"
        ckpt_p = out_dir / f"_ckpt_2b_dv139_{tag}.parquet"
        rows: list[dict[str, Any]] = []
        done: set[str] = set()
        if ckpt_p.exists() and limit is None:
            prev = pd.read_parquet(ckpt_p)
            rows = prev.to_dict(orient="records")
            done = set(prev["lesion_uid"].astype(str))
            if len(done) >= len(run_df):
                print(f"[2B {tag}] Already complete ({len(done)}/{len(run_df)}), skipping.", flush=True)
                all_frames.append(prev)
                continue

        model, proc = _load_vlm_strict_bf16(mid, hf_token)
        first_param = next(model.parameters())
        dev = first_param.device
        dtype_s = str(first_param.dtype)
        t0 = time.monotonic()

        for r in run_df.itertuples(index=False):
            uid = str(r.lesion_uid)
            if uid in done:
                continue
            rgbs = _load_rgb_images(_resolve_dual_images(r, root), mid)
            age_s = str(int(r.age)) if pd.notna(r.age) else "unknown"
            sex_s = str(r.sex) if pd.notna(r.sex) else "unknown"
            site_s = str(r.anatomical_site)
            mod_s = str(r.modality)
            img_parts = [{"type": "image", "image": im} for im in rgbs]
            prefix = "Image 1 is a dermoscopic view and Image 2 is a macroscopic clinical view of the same skin lesion. "

            rec: dict[str, Any] = {
                "model_tag": tag,
                "model_id": mid,
                "lesion_uid": uid,
                "model_dtype": dtype_s,
                "view_mode": "dual_view",
            }
            for pkey in ("P1_mal_aligned", "P3_biopsy_orig"):
                ptxt = prefix + PROMPTS[pkey].format(age=age_s, sex=sex_s, anatomical_site=site_s, modality=mod_s)
                msgs = [{"role": "user", "content": img_parts + [{"type": "text", "text": ptxt}]}]
                p_lp, lpy, lpn, mass = _forward_yes_no(model, proc, msgs, rgbs, mid, dev)
                assert np.isfinite(p_lp), f"Non-finite dual-view {pkey} for {tag} {uid}"
                rec[f"p_{pkey}"] = p_lp
                rec[f"logp_yes_{pkey}"] = lpy
                rec[f"logp_no_{pkey}"] = lpn
                rec[f"mass_{pkey}"] = mass

            rows.append(rec)
            done.add(uid)
            if limit is None and (len(rows) % 25 == 0 or len(rows) == len(run_df)):
                pd.DataFrame(rows).to_parquet(ckpt_p, index=False)
                print(f"  [2B {tag}] {len(rows)}/{len(run_df)} t={time.monotonic()-t0:.1f}s P1={rec['p_P1_mal_aligned']:.3f} P3={rec['p_P3_biopsy_orig']:.3f}", flush=True)
            elif limit is not None:
                print(f"  [SMOKE 2B {tag}] {len(rows)}/{len(run_df)} P1={rec['p_P1_mal_aligned']:.4f} P3={rec['p_P3_biopsy_orig']:.4f}", flush=True)

        all_frames.append(pd.DataFrame(rows))
        del model, proc
        torch.cuda.empty_cache()

    if limit is None and all_frames:
        out_p = out_dir / "vlm500_natcomm_dualview139_bf16.parquet"
        pd.concat(all_frames, ignore_index=True).to_parquet(out_p, index=False)
        print(f"Saved {out_p}", flush=True)


def run_task_2c_cot(
    models: list[str],
    pool_df: pd.DataFrame,
    root: Path,
    out_dir: Path,
    hf_token: Optional[str],
    limit: Optional[int] = None,
    max_cot_tokens: int = 220,
) -> None:
    """Task 2C: Controlled Test-Time CoT (max 220 tokens) -> Forced P1 Malignancy 6-variant Yes/No Log-Odds."""
    run_df = pool_df.head(limit) if limit is not None else pool_df
    all_frames = []

    for mid in models:
        tag = _model_tag(mid) + "_cot"
        ckpt_p = out_dir / f"_ckpt_2c_cot500_{tag}.parquet"
        rows: list[dict[str, Any]] = []
        done: set[str] = set()
        if ckpt_p.exists() and limit is None:
            prev = pd.read_parquet(ckpt_p)
            rows = prev.to_dict(orient="records")
            done = set(prev["lesion_uid"].astype(str))
            if len(done) >= len(run_df):
                print(f"[2C {tag}] Already complete ({len(done)}/{len(run_df)}), skipping.", flush=True)
                all_frames.append(prev)
                continue

        model, proc = _load_vlm_strict_bf16(mid, hf_token)
        first_param = next(model.parameters())
        dev = first_param.device
        dtype_s = str(first_param.dtype)
        t0 = time.monotonic()

        for r in run_df.itertuples(index=False):
            uid = str(r.lesion_uid)
            if uid in done:
                continue
            rgbs = _load_rgb_images([_resolve_primary_image(r, root)], mid)
            age_s = str(int(r.age)) if pd.notna(r.age) else "unknown"
            sex_s = str(r.sex) if pd.notna(r.sex) else "unknown"
            site_s = str(r.anatomical_site)
            mod_s = str(r.modality)
            img_parts = [{"type": "image", "image": im} for im in rgbs]

            # Step 1: Greedy structured clinical reasoning (no forced label)
            cot_user = (
                f"Patient age={age_s}, sex={sex_s}, anatomical_site={site_s}, modality={mod_s}. "
                "Analyze the lesion morphology and summarize your clinical differential diagnosis."
            )
            msgs_cot = [
                {"role": "system", "content": COT_SYSTEM_PROMPT},
                {"role": "user", "content": img_parts + [{"type": "text", "text": cot_user}]},
            ]
            inputs_cot = _encode_messages(proc, msgs_cot, rgbs, mid, dev)
            with torch.inference_mode():
                gen_ids = model.generate(**inputs_cot, max_new_tokens=max_cot_tokens, do_sample=False)
            gen_trim = gen_ids[:, inputs_cot["input_ids"].shape[1] :]
            cot_text = proc.batch_decode(gen_trim, skip_special_tokens=True)[0].strip()
            cot_n_tokens = int(gen_trim.shape[1])
            del gen_ids, gen_trim, inputs_cot

            # Step 2: Condition on generated clinical reasoning -> extract exact 6-variant P1 Yes/No log-odds
            msgs_final = [
                {"role": "system", "content": COT_SYSTEM_PROMPT},
                {"role": "user", "content": img_parts + [{"type": "text", "text": cot_user}]},
                {"role": "assistant", "content": [{"type": "text", "text": cot_text}]},
                {"role": "user", "content": [{"type": "text", "text": COT_FOLLOWUP_PROMPT}]},
            ]
            p_cot, lpy, lpn, mass = _forward_yes_no(model, proc, msgs_final, rgbs, mid, dev)
            assert np.isfinite(p_cot), f"Non-finite CoT logprob for {tag} {uid}"

            rows.append({
                "model_tag": tag,
                "model_id": mid,
                "lesion_uid": uid,
                "p_cot_P1": p_cot,
                "logp_yes_cot_P1": lpy,
                "logp_no_cot_P1": lpn,
                "mass_cot_P1": mass,
                "cot_tokens": cot_n_tokens,
                "cot_text": cot_text[:1000],
                "model_dtype": dtype_s,
            })
            done.add(uid)
            if limit is None and (len(rows) % 25 == 0 or len(rows) == len(run_df)):
                pd.DataFrame(rows).to_parquet(ckpt_p, index=False)
                print(f"  [2C {tag}] {len(rows)}/{len(run_df)} t={time.monotonic()-t0:.1f}s p_cot={p_cot:.3f} mass={mass:.4f} toks={cot_n_tokens}", flush=True)
            elif limit is not None:
                print(f"  [SMOKE 2C {tag}] {len(rows)}/{len(run_df)} p_cot={p_cot:.4f} mass={mass:.4f} toks={cot_n_tokens} txt={cot_text[:120]!r}", flush=True)
            if len(rows) % 50 == 0:
                torch.cuda.empty_cache()

        all_frames.append(pd.DataFrame(rows))
        del model, proc
        torch.cuda.empty_cache()

    if limit is None and all_frames:
        out_p = out_dir / "vlm500_natcomm_cot500_bf16.parquet"
        pd.concat(all_frames, ignore_index=True).to_parquet(out_p, index=False)
        print(f"Saved {out_p}", flush=True)


def run_task_2d_zeroshot_encoders(
    pool_df: pd.DataFrame,
    root: Path,
    out_dir: Path,
    hf_token: Optional[str],
    limit: Optional[int] = None,
) -> None:
    """Task 2D: Zero-shot frozen DermFM-Zero & DermLIP-PanDerm (zero LoRA) on VLM-500 for exact zero-shot parity."""
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    run_df = pool_df.head(limit) if limit is not None else pool_df
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Clinical malignancy vs benign text prompt ensemble (matched to P1_mal_aligned)
    mal_prompts = [
        "a dermatology image of a malignant skin cancer lesion",
        "a skin lesion of melanoma",
        "a skin lesion of basal cell carcinoma",
        "a skin lesion of squamous cell carcinoma",
        "a skin lesion of actinic keratosis or intraepidermal carcinoma",
    ]
    ben_prompts = [
        "a dermatology image of a benign skin lesion",
        "a benign melanocytic nevus",
        "a benign seborrheic keratosis or solar lentigo",
        "a benign dermatofibroma or vascular skin lesion",
        "a non-cancerous benign skin growth",
    ]
    all_texts = mal_prompts + ben_prompts
    n_mal_p = len(mal_prompts)
    rows: list[dict[str, Any]] = []

    dermfm_src = root / "third_party" / "DermFM-Zero" / "src"
    specs = [
        ("dermfm_zero_zeroshot", "hf-hub:redlessone/DermFM-Zero", True),
        ("dermlip_panderm_zeroshot", "hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256", False),
    ]
    for tag, hub_id, use_fork in specs:
        print(f"\n[2D] Loading zero-shot frozen {tag} ({hub_id})...", flush=True)
        saved_mods = {}
        inserted = False
        try:
            if use_fork and dermfm_src.exists():
                saved_mods = {k: v for k, v in list(sys.modules.items()) if k == "open_clip" or k.startswith("open_clip.")}
                for k in saved_mods:
                    sys.modules.pop(k, None)
                sys.path.insert(0, str(dermfm_src))
                inserted = True
            import open_clip

            clip_m, _, preprocess = open_clip.create_model_and_transforms(hub_id)
            tokenizer = open_clip.get_tokenizer(hub_id)
            # transformers>=5.0 removed BertTokenizer.batch_encode_plus; shim to __call__ preserving clean_fn/strip_sep_token
            if hasattr(tokenizer, "tokenizer") and not hasattr(tokenizer.tokenizer, "batch_encode_plus"):
                tokenizer.tokenizer.batch_encode_plus = tokenizer.tokenizer.__call__
            clip_m = clip_m.to(dev).eval()

            with torch.inference_mode():
                tok_in = tokenizer(all_texts).to(dev)
                txt_feat = clip_m.encode_text(tok_in)
                if isinstance(txt_feat, tuple):
                    txt_feat = txt_feat[0]
                txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                logit_scale = float(clip_m.logit_scale.exp().item()) if hasattr(clip_m, "logit_scale") else 100.0

                for r in run_df.itertuples(index=False):
                    ip = _resolve_primary_image(r, root)
                    with Image.open(ip) as im:
                        im_t = preprocess(im.convert("RGB")).unsqueeze(0).to(dev)
                    im_feat = clip_m.encode_image(im_t)
                    if isinstance(im_feat, tuple):
                        im_feat = im_feat[0]
                    im_feat = im_feat / im_feat.norm(dim=-1, keepdim=True)
                    sims = (logit_scale * (im_feat @ txt_feat.T)).squeeze(0).float().cpu().numpy()
                    probs = softmax(sims)
                    p_mal_zs = float(probs[:n_mal_p].sum())
                    p_mel_zs = float(probs[1] / max(1e-12, probs[1] + probs[n_mal_p:].sum()))
                    rows.append({
                        "model_tag": tag,
                        "model_id": hub_id,
                        "lesion_uid": str(r.lesion_uid),
                        "p_zeroshot_mal": p_mal_zs,
                        "p_zeroshot_mel_vs_ben": p_mel_zs,
                        "logit_diff_mal_ben": float(logsumexp(sims[:n_mal_p]) - logsumexp(sims[n_mal_p:])),
                    })
            print(f"  [2D {tag}] Completed {len(run_df)} lesions.", flush=True)
            del clip_m
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        finally:
            if inserted:
                sys.path.remove(str(dermfm_src))
                for k in [k for k in list(sys.modules.keys()) if k == "open_clip" or k.startswith("open_clip.")]:
                    sys.modules.pop(k, None)
                sys.modules.update(saved_mods)

    if limit is None and rows:
        out_p = out_dir / "vlm500_natcomm_zeroshot_encoders.parquet"
        pd.DataFrame(rows).to_parquet(out_p, index=False)
        print(f"Saved {out_p} ({len(rows)} rows)", flush=True)
    elif limit is not None:
        print(f"[SMOKE 2D PASS] {len(rows)} rows; sample={rows[0] if rows else None}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Nature Communications Phase 2 VLM & Zero-Shot Suite (Strict CUDA bf16).")
    ap.add_argument("--project-root", type=Path, default=Path("."))
    ap.add_argument("--pool-parquet", type=Path, default=Path("data/processed/vlm500_pool.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/natcomm_phase2"))
    ap.add_argument("--tasks", nargs="+", default=["2a", "2b", "2c", "2d"], choices=["2a", "2b", "2c", "2d"])
    ap.add_argument("--models-2a", nargs="+", default=DEFAULT_6_MODELS)
    ap.add_argument("--models-2b", nargs="+", default=DEFAULT_4_SCALING_MODELS)
    ap.add_argument("--models-2c", nargs="+", default=DEFAULT_4_SCALING_MODELS)
    ap.add_argument("--limit", type=int, default=None, help="Smoke-test first N images without overwriting full outputs.")
    ap.add_argument("--dry-run", action="store_true", help="Offline CPU smoke check of prompts, 6-variant extractor & JSON parser.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    root = args.project_root.resolve()
    pool_p = args.pool_parquet if args.pool_parquet.is_absolute() else root / args.pool_parquet
    pool_df = pd.read_parquet(pool_p)
    assert len(pool_df) == 500, f"Expected 500 pool rows, got {len(pool_df)}"

    if args.dry_run:
        class _DTok:
            def encode(self, s: str, add_special_tokens: bool = False):
                return [10] if "y" in s.lower() else [20]

        lg = torch.zeros(100)
        lg[10] = 1.5
        lg[20] = -0.5
        p, lpy, lpn, mass = _extract_yes_no_6var(lg, _DTok())
        assert abs(p - float(expit(2.0))) < 1e-5 and 0.0 < mass < 1.0
        pv = _parse_mal_verbal_json('{"is_malignant": true, "malignancy_prob_pct": 82, "top_diagnosis": "melanoma", "rationale": "atypia"}')
        assert pv["native_json_ok"] and abs(pv["p_verbal"] - 0.82) < 1e-6
        print(f"[DRY-RUN PASS] pool={len(pool_df)}, prompts={list(PROMPTS.keys())}, p={p:.4f}, verbal={pv['p_verbal']:.2f}", flush=True)
        return 0

    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN")

    if "2d" in args.tasks:
        run_task_2d_zeroshot_encoders(pool_df, root, out_dir, hf_token, limit=args.limit)
    if "2a" in args.tasks:
        run_task_2a_construct(args.models_2a, pool_df, root, out_dir, hf_token, limit=args.limit)
    if "2b" in args.tasks:
        run_task_2b_dualview(args.models_2b, pool_df, root, out_dir, hf_token, limit=args.limit)
    if "2c" in args.tasks:
        run_task_2c_cot(args.models_2c, pool_df, root, out_dir, hf_token, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
