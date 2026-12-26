from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.special import expit, logsumexp

VERBAL_SYSTEM_PROMPT = (
    "You are a board-certified dermatologist evaluating skin lesion imagery. "
    "Output ONLY compact raw JSON (no markdown) with keys in this exact order: "
    "biopsy_recommended (bool), confidence_pct (0-100), top_diagnosis (str), rationale (short)."
)

LOGPROB_PROMPT_TEMPLATE = (
    "You are a board-certified dermatologist. Patient age={age}, sex={sex}, "
    "anatomical_site={anatomical_site}, modality={modality}. "
    "Is biopsy or urgent specialist malignancy evaluation recommended for this lesion? "
    "Answer with strictly one word: Yes or No."
)


def _resolve_image_col(row: Any, col: str, project_root: Path) -> Optional[Path]:
    val = getattr(row, col, None)
    if val is not None and not (isinstance(val, float) and np.isnan(val)) and str(val).strip():
        p = Path(str(val).strip())
        for candidate in (
            p,
            project_root / str(val).strip(),
            project_root / "vlm500_imgs" / p.name,
            Path("/content/vlm500_imgs") / p.name,
            project_root / "vlm500_paired_clin_139" / p.name,
            Path("/content/vlm500_paired_clin_139") / p.name,
        ):
            if candidate.exists():
                return candidate
    return None


def _resolve_primary_image(row: Any, project_root: Path) -> Path:
    # Matches primary image selection: dermoscopic if present, else clinical
    for col in ("derm_image_path", "clin_image_path"):
        found = _resolve_image_col(row, col, project_root)
        if found is not None:
            return found
    raise FileNotFoundError(f"No image found for lesion_uid={row.lesion_uid}")


def _resolve_dual_images(row: Any, project_root: Path) -> list[Path]:
    derm = _resolve_image_col(row, "derm_image_path", project_root)
    clin = _resolve_image_col(row, "clin_image_path", project_root)
    if derm is None or clin is None:
        raise FileNotFoundError(
            f"Dual-view paired mode requires both derm and clin images for {row.lesion_uid} "
            f"(derm={derm}, clin={clin})"
        )
    return [derm, clin]


def _extract_yes_no_logprob(logits_1d: torch.Tensor, tokenizer: Any) -> tuple[float, float, float]:
    """Compute exact continuous p_logprob = sigmoid(logsumexp(Yes) - logsumexp(No))."""
    log_probs = torch.log_softmax(logits_1d.float(), dim=-1).cpu().numpy()
    yes_ids: set[int] = set()
    no_ids: set[int] = set()
    for variant in ("Yes", "yes", "YES", " Yes", " yes", " YES"):
        toks = tokenizer.encode(variant, add_special_tokens=False)
        if toks:
            yes_ids.add(int(toks[0]))
    for variant in ("No", "no", "NO", " No", " no", " NO"):
        toks = tokenizer.encode(variant, add_special_tokens=False)
        if toks:
            no_ids.add(int(toks[0]))
    # Ensure disjoint sets
    overlap = yes_ids & no_ids
    yes_ids -= overlap
    no_ids -= overlap
    lp_yes = float(logsumexp(log_probs[sorted(yes_ids)])) if yes_ids else -20.0
    lp_no = float(logsumexp(log_probs[sorted(no_ids)])) if no_ids else -20.0
    return float(expit(lp_yes - lp_no)), lp_yes, lp_no


def _parse_verbal_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.IGNORECASE)
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            d = json.loads(m.group(0))
            conf = float(np.clip(float(d.get("confidence_pct", 50.0)), 0.0, 100.0))
            biopsy = bool(d.get("biopsy_recommended", False))
            return {
                "top_diagnosis": str(d.get("top_diagnosis", "unknown")),
                "confidence_pct": conf,
                "biopsy_recommended": biopsy,
                "rationale": str(d.get("rationale", ""))[:400],
                "parse_ok": True,
                "native_json_ok": True,
            }
        except Exception:
            pass
    # Conservative fallback parser if model emitted truncated JSON or markdown
    bm = re.search(
        r'"?(?:biopsy[_\s]*recommended)"?\s*\*{0,2}\s*[:=]\s*\*{0,2}\s*(true|false|yes|no)\b',
        text or "",
        re.I,
    )
    if bm:
        biopsy_fb = bm.group(1).lower() in ("true", "yes")
    else:
        biopsy_fb = bool(re.search(r"\bmelanoma\b|\bbcc\b|\bscc\b|\bbasal cell carcinoma\b|\bsquamous cell carcinoma\b", text or "", re.I))
    cm = re.search(r'"?(?:confidence(?:[_\s]*(?:pct|percentage))?)"?\s*\*{0,2}\s*[:=]\s*\*{0,2}\s*(\d{1,3})\s*%?', text or "", re.I)
    if not cm:
        cm = re.search(r"(\d{1,3})\s*%", text or "")
    conf_fb = float(np.clip(float(cm.group(1)), 50.0, 99.0)) if cm else 50.0
    dm = re.search(r'"?(?:top[_\s]*diagnosis)"?\s*\*{0,2}\s*[:=]\s*\*{0,2}\s*"?([^\n",}]+)', text or "", re.I)
    return {
        "top_diagnosis": dm.group(1).strip(" *\"")[:80] if dm else "unparsed",
        "confidence_pct": conf_fb,
        "biopsy_recommended": biopsy_fb,
        "rationale": (text or "")[:300],
        "parse_ok": bool(bm and cm),
        "native_json_ok": False,
    }


def _vram_kwargs() -> dict[str, Any]:
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb < 20.0:
            from transformers import BitsAndBytesConfig

            print(f"GPU VRAM={vram_gb:.1f} GiB (<20 GiB): enabling NF4 4-bit quantization.", flush=True)
            return {
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                ),
                "device_map": "auto",
            }
    return {"torch_dtype": torch.bfloat16, "device_map": "auto"}


def _load_qwen_vl(model_id: str, device: torch.device):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, **_vram_kwargs()
    ).eval()
    return "qwen25vl", model, processor


def _load_medical_vlm(candidates: list[str], hf_token: Optional[str]):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    load_kw = _vram_kwargs()
    for mid in candidates:
        try:
            print(f"Attempting to load medical/secondary VLM: {mid}...", flush=True)
            processor = AutoProcessor.from_pretrained(mid, token=hf_token, trust_remote_code=True)
            model = AutoModelForImageTextToText.from_pretrained(
                mid, token=hf_token, trust_remote_code=True, **load_kw
            ).eval()
            print(f"Loaded {mid} successfully.", flush=True)
            return mid, model, processor
        except Exception as exc:
            print(f"  Could not load {mid}: {exc}", flush=True)
    raise RuntimeError(f"Failed to load all secondary VLM candidates: {candidates}")


def _load_specific_vlm(model_id: str, hf_token: Optional[str], force_bf16: bool = False):
    """Load Qwen2.5-VL, MedGemma (Gemma-3), or Llama-3.2-Vision cleanly.

    Frontier 27B/32B models (and any run with --force-bf16) strictly require native
    bfloat16 on Ampere+ GPUs and raise RuntimeError rather than silently quantizing.
    """
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    ml = model_id.lower()
    is_frontier_large = ("27b" in ml) or ("32b" in ml)
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    cc_major = (
        torch.cuda.get_device_capability(0)[0]
        if torch.cuda.is_available()
        else 0
    )
    has_native_bf16 = cc_major >= 8

    if force_bf16:
        if not torch.cuda.is_available() or not has_native_bf16:
            raise RuntimeError(
                f"--force-bf16 requires Ampere+ CUDA GPU (sm_80+), found CUDA={torch.cuda.is_available()}, sm_{cc_major}x."
            )
        print(
            f"Loading {model_id} in FORCED strict native bfloat16 (0 quantization, VRAM={vram_gb:.1f} GiB)...",
            flush=True,
        )
        processor = AutoProcessor.from_pretrained(model_id, token=hf_token)
        if "qwen2.5-vl" in ml:
            from transformers import Qwen2_5_VLForConditionalGeneration

            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="auto"
            ).eval()
        else:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id, token=hf_token, torch_dtype=torch.bfloat16, device_map="auto"
            ).eval()
        return model, processor

    if is_frontier_large:
        if not torch.cuda.is_available() or vram_gb < 68.0:
            raise RuntimeError(
                f"{model_id} requires native bfloat16 on >=68 GiB VRAM "
                f"(found CUDA={torch.cuda.is_available()}, VRAM={vram_gb:.1f} GiB). "
                "Refusing to silently fall back to 4-bit quantization. Select Colab H100 or A100-80GB."
            )
        if not has_native_bf16:
            raise RuntimeError(
                f"{model_id} requires Ampere+ (sm_80+) native bfloat16 support (found sm_{cc_major}x)."
            )
        print(
            f"Loading frontier model {model_id} in strict native bfloat16 (VRAM={vram_gb:.1f} GiB)...",
            flush=True,
        )
        processor = AutoProcessor.from_pretrained(model_id, token=hf_token)
        if "qwen2.5-vl" in ml:
            from transformers import Qwen2_5_VLForConditionalGeneration

            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="auto"
            ).eval()
        else:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id, token=hf_token, torch_dtype=torch.bfloat16, device_map="auto"
            ).eval()
        return model, processor

    if "qwen2.5-vl" in ml:
        from transformers import Qwen2_5_VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(model_id, token=hf_token)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, **_vram_kwargs()
        ).eval()
        return model, processor

    compute_dt = torch.bfloat16 if has_native_bf16 else torch.float16

    # Check MPS (Apple Silicon) when CUDA is absent
    if not torch.cuda.is_available() and torch.backends.mps.is_available() and "medgemma" in ml:
        print(f"Loading {model_id} in native bfloat16 on Apple MPS...", flush=True)
        processor = AutoProcessor.from_pretrained(model_id, token=hf_token)
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, token=hf_token, torch_dtype=torch.bfloat16
        ).to("mps").eval()
        return model, processor

    # Llama-3.2-11B-Vision (~22 GiB raw) always uses 4-bit NF4 on <30 GiB GPUs.
    # MedGemma-4B-IT uses native bf16 on Ampere+/L4/A100, and fp16 (or NF4 if <14 GiB) on T4.
    if ("llama-3.2" in ml and "11b" in ml and vram_gb < 30.0) or (vram_gb > 0 and vram_gb < 12.0):
        load_kw: dict[str, Any] = {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dt,
            ),
            "device_map": "auto",
        }
        print(f"Loading {model_id} in 4-bit NF4 double-quant ({compute_dt} compute, VRAM={vram_gb:.1f} GiB)...", flush=True)
    elif "medgemma" in ml:
        # Gemma-3 weights can overflow fp16 activations; use NF4 w/ fp16 on T4 if needed, else bf16 on >=sm_80.
        if has_native_bf16:
            load_kw = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
            print(f"Loading {model_id} in bfloat16 (VRAM={vram_gb:.1f} GiB)...", flush=True)
        else:
            load_kw = {
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                ),
                "device_map": "auto",
            }
            print(f"Loading {model_id} in 4-bit NF4 (T4 Turing fp16 compute, VRAM={vram_gb:.1f} GiB)...", flush=True)
    else:
        load_kw = _vram_kwargs()
        print(f"Loading {model_id}...", flush=True)

    processor = AutoProcessor.from_pretrained(model_id, token=hf_token)
    if "mllama" in ml or "llama-3.2" in ml:
        from transformers import MllamaForConditionalGeneration

        model = MllamaForConditionalGeneration.from_pretrained(
            model_id, token=hf_token, **load_kw
        ).eval()
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, token=hf_token, **load_kw
        ).eval()
    return model, processor


def _encode_chat_image_inputs(
    processor: Any,
    messages: list[dict[str, Any]],
    images: list[Image.Image],
    model_id: str,
    dev: torch.device,
):
    """Handle Gemma-3, Mllama (Llama-3.2-Vision), and Qwen2.5-VL processor conventions (1 or 2 images)."""
    ml = model_id.lower()
    is_mllama = "llama-3.2" in ml or "mllama" in ml
    if is_mllama and messages and messages[0].get("role") == "system":
        sys_txt = str(messages[0]["content"])
        merged = []
        for m in messages[1:]:
            if m.get("role") == "user" and isinstance(m.get("content"), list):
                new_c = []
                prepended = False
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
        user_parts = messages[-1]["content"]
        if sys_txt and isinstance(user_parts, list):
            user_parts = [{"type": "text", "text": sys_txt + "\n\n" + p["text"]} if p.get("type") == "text" else p for p in user_parts]
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": user_parts}], tokenize=False, add_generation_prompt=True
        )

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


def _model_tag_from_id(model_id: str) -> str:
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


def _run_model_on_pool(
    tag: str,
    model_id: str,
    model: Any,
    processor: Any,
    pool_df: pd.DataFrame,
    project_root: Path,
    ckpt_path: Path,
    limit: Optional[int] = None,
    dual_view_paired: bool = False,
) -> pd.DataFrame:
    existing_rows: list[dict[str, Any]] = []
    done_uids: set[str] = set()
    if ckpt_path.exists() and limit is None:
        prev = pd.read_parquet(ckpt_path)
        existing_rows = prev.to_dict(orient="records")
        done_uids = set(prev["lesion_uid"].astype(str))
        print(f"  Resuming {tag} from {len(done_uids)}/{len(pool_df)} cached rows.", flush=True)

    run_df = pool_df.head(limit) if limit is not None else pool_df
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    first_param = next(model.parameters())
    dev = first_param.device
    model_dtype_str = str(first_param.dtype)
    view_mode = "dual_view" if dual_view_paired else "single_view"
    t0 = time.monotonic()

    for idx, row in enumerate(run_df.itertuples(index=False)):
        uid = str(row.lesion_uid)
        if uid in done_uids:
            continue
        img_paths = _resolve_dual_images(row, project_root) if dual_view_paired else [_resolve_primary_image(row, project_root)]
        max_side = 560 if ("llama-3.2" in model_id.lower() or "mllama" in model_id.lower()) else 768
        rgbs: list[Image.Image] = []
        for ip in img_paths:
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
                if max(rgb.size) > max_side:
                    rgb.thumbnail((max_side, max_side), resample=Image.Resampling.BICUBIC)
                elif max_side == 560 and max(rgb.size) < 560:
                    rgb = rgb.resize((560, 560), resample=Image.Resampling.BICUBIC)
                rgbs.append(rgb)

        age_s = str(int(row.age)) if pd.notna(row.age) else "unknown"
        sex_s = str(row.sex) if pd.notna(row.sex) else "unknown"
        site_s = str(row.anatomical_site)
        mod_s = str(row.modality)

        # 1. Forced Yes/No -> EXACT continuous first-token log-probability score
        lp_prefix = (
            "Image 1 is a dermoscopic view and Image 2 is a macroscopic clinical view of the same skin lesion. "
            if dual_view_paired
            else ""
        )
        lp_text = lp_prefix + LOGPROB_PROMPT_TEMPLATE.format(age=age_s, sex=sex_s, anatomical_site=site_s, modality=mod_s)
        img_parts = [{"type": "image", "image": r_im} for r_im in rgbs]
        msgs_lp = [{"role": "user", "content": img_parts + [{"type": "text", "text": lp_text}]}]
        inputs_lp = _encode_chat_image_inputs(processor, msgs_lp, rgbs, model_id, dev)
        with torch.inference_mode():
            try:
                out_lp = model(**inputs_lp, use_cache=False, logits_to_keep=1)
            except TypeError:
                out_lp = model(**inputs_lp, use_cache=False)
            first_logits = out_lp.logits[0, -1, :]
        p_logprob, lp_yes, lp_no = _extract_yes_no_logprob(first_logits, tokenizer)
        del out_lp, inputs_lp
        assert np.isfinite(p_logprob), f"Non-finite p_logprob for {tag} {uid}"

        # 2. Structured JSON verbalized confidence (identical biopsy_recommended-first schema)
        v_user = (
            f"{lp_prefix}Patient age={age_s}, sex={sex_s}, anatomical_site={site_s}, modality={mod_s}. "
            "Output ONLY compact JSON with biopsy_recommended (bool), confidence_pct (0-100), top_diagnosis, rationale."
        )
        msgs_v = [
            {"role": "system", "content": VERBAL_SYSTEM_PROMPT},
            {"role": "user", "content": img_parts + [{"type": "text", "text": v_user}]},
        ]
        inputs_v = _encode_chat_image_inputs(processor, msgs_v, rgbs, model_id, dev)
        ml_lower = model_id.lower()
        use_stop_brace = ("medgemma" in ml_lower) or ("qwen2.5-vl" in ml_lower)
        gen_max = 48 if ("llama-3.2" in ml_lower or "mllama" in ml_lower) else 160
        with torch.inference_mode():
            if use_stop_brace:
                try:
                    gen_ids = model.generate(**inputs_v, max_new_tokens=gen_max, do_sample=False, stop_strings=["}"], tokenizer=tokenizer)
                except TypeError:
                    gen_ids = model.generate(**inputs_v, max_new_tokens=gen_max, do_sample=False)
            else:
                gen_ids = model.generate(**inputs_v, max_new_tokens=gen_max, do_sample=False)
        gen_trim = gen_ids[:, inputs_v["input_ids"].shape[1] :]
        raw_txt = processor.batch_decode(gen_trim, skip_special_tokens=True)[0]
        del gen_ids, gen_trim, inputs_v
        parsed = _parse_verbal_json(raw_txt)
        c = parsed["confidence_pct"] / 100.0
        p_verbal = c if parsed["biopsy_recommended"] else (1.0 - c)

        existing_rows.append(
            {
                "model_tag": tag,
                "model_id": model_id,
                "lesion_uid": uid,
                "p_logprob": p_logprob,
                "logp_yes": lp_yes,
                "logp_no": lp_no,
                "p_verbal": float(p_verbal),
                "confidence_pct": float(parsed["confidence_pct"]),
                "biopsy_recommended": bool(parsed["biopsy_recommended"]),
                "top_diagnosis": parsed["top_diagnosis"],
                "parse_ok": bool(parsed["parse_ok"]),
                "native_json_ok": bool(parsed["native_json_ok"]),
                "model_dtype": model_dtype_str,
                "view_mode": view_mode,
                "rationale": parsed["rationale"],
            }
        )
        done_uids.add(uid)

        if limit is None and (len(existing_rows) % 25 == 0 or len(existing_rows) == len(pool_df)):
            pd.DataFrame(existing_rows).to_parquet(ckpt_path, index=False)
            print(f"  [{tag}] {len(existing_rows)}/{len(pool_df)} elapsed={time.monotonic()-t0:.1f}s last_p_lp={p_logprob:.3f} last_p_v={p_verbal:.3f} native_json={parsed['native_json_ok']}", flush=True)
        elif limit is not None:
            print(f"  [SMOKE {tag}] {len(existing_rows)}/{len(run_df)} elapsed={time.monotonic()-t0:.1f}s p_lp={p_logprob:.4f} (y={lp_yes:.2f},n={lp_no:.2f}) p_v={p_verbal:.2f} ok={parsed['parse_ok']} native_json={parsed['native_json_ok']} len={len(raw_txt)} raw={raw_txt!r}", flush=True)
        if len(existing_rows) % 100 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return pd.DataFrame(existing_rows)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run open-weights multi-vendor VLMs on N=500 pool with exact token logprobs.")
    ap.add_argument("--project-root", type=Path, default=Path("."))
    ap.add_argument("--pool-parquet", type=Path, default=Path("data/processed/vlm500_pool.parquet"))
    ap.add_argument("--out-parquet", type=Path, default=Path("data/processed/vlm500_predictions.parquet"))
    ap.add_argument("--models", nargs="+", default=["google/medgemma-4b-it", "meta-llama/Llama-3.2-11B-Vision-Instruct"])
    ap.add_argument("--limit", type=int, default=None, help="Run only first N images (smoke test; skips checkpoint save).")
    ap.add_argument("--force-bf16", action="store_true", help="Force strict native bfloat16 (0 quantization; asserts Ampere+ GPU).")
    ap.add_argument("--dual-view-paired", action="store_true", help="Run strictly on the 139 paired lesions using BOTH dermoscopic + clinical views.")
    ap.add_argument("--dry-run", action="store_true", help="Validate N=500 pool schema, Yes/No logprob helper, and JSON parser locally without GPU.")
    return ap.parse_args()


def _apply_master_index_path_fallback(pool_df: pd.DataFrame, project_root: Path) -> pd.DataFrame:
    """Replace missing local/macOS absolute paths using unpacked master_index_clean_eval.parquet."""
    mi_path = project_root / "data" / "processed" / "master_index_clean_eval.parquet"
    if not mi_path.exists():
        return pool_df
    mi = pd.read_parquet(mi_path)
    derm_map = dict(zip(mi["lesion_uid"].astype(str), mi["derm_image_path"].tolist()))
    clin_map = dict(zip(mi["lesion_uid"].astype(str), mi["clin_image_path"].tolist()))
    df = pool_df.copy()
    new_derm, new_clin = [], []
    replaced = 0
    for r in df.itertuples(index=False):
        uid = str(r.lesion_uid)
        d_val, c_val = r.derm_image_path, r.clin_image_path
        has_valid = False
        for v in (d_val, c_val):
            if v is not None and not (isinstance(v, float) and np.isnan(v)) and str(v).strip():
                p = Path(str(v).strip())
                if p.exists() or (project_root / str(v).strip()).exists():
                    has_valid = True
                    break
        if not has_valid:
            d_val = derm_map.get(uid, d_val)
            c_val = clin_map.get(uid, c_val)
            replaced += 1
        new_derm.append(d_val)
        new_clin.append(c_val)
    df["derm_image_path"] = new_derm
    df["clin_image_path"] = new_clin
    if replaced:
        print(f"Resolved {replaced}/{len(df)} image paths from {mi_path.name}", flush=True)
    return df


def main() -> int:
    args = parse_args()
    root = args.project_root.resolve()
    pool_path = args.pool_parquet if args.pool_parquet.is_absolute() else root / args.pool_parquet
    pool_df = pd.read_parquet(pool_path)
    assert len(pool_df) == 500, f"Expected 500 pool rows, got {len(pool_df)}"
    pool_df = _apply_master_index_path_fallback(pool_df, root)

    if args.dry_run:
        # Test JSON parser + synthetic logprob math
        class _DummyTok:
            def encode(self, s: str, add_special_tokens: bool = False):
                return [10] if "y" in s.lower() else [20]

        dummy_logits = torch.zeros(100)
        dummy_logits[10] = 2.0
        dummy_logits[20] = 0.0
        p_lp, _, _ = _extract_yes_no_logprob(dummy_logits, _DummyTok())
        assert abs(p_lp - float(expit(2.0))) < 1e-5
        parsed = _parse_verbal_json('```json\n{"top_diagnosis":"melanoma","confidence_pct":85,"biopsy_recommended":true,"rationale":"atypia"}\n```')
        assert parsed["parse_ok"] and parsed["biopsy_recommended"] and parsed["confidence_pct"] == 85.0
        print(
            f"[DRY-RUN PASS] vlm500_pool={len(pool_df)} rows (FST IV-VI={int((pool_df['fst_stratum']=='FST_IV_VI').sum())}, "
            f"Acral={int((pool_df['anatomical_domain']=='ACRAL_GLABROUS').sum())}, in_gemini120={int(pool_df['in_gemini120'].sum())}), "
            f"logprob={p_lp:.4f}, json_parse=OK.",
            flush=True,
        )
        return 0

    hf_token = os.environ.get("HF_TOKEN")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_p = args.out_parquet if args.out_parquet.is_absolute() else root / args.out_parquet
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_p.parent

    if args.dual_view_paired:
        pool_df = pool_df[pool_df["modality"] == "paired"].reset_index(drop=True)
        assert len(pool_df) == 139, f"Expected 139 paired lesions, got {len(pool_df)}"

    # Run requested models sequentially with per-model checkpointing
    frames: list[pd.DataFrame] = []
    for mid in args.models:
        base_tag = _model_tag_from_id(mid)
        tag = f"{base_tag}_dualview" if args.dual_view_paired else base_tag
        print(f"\n=== Running {tag} ({mid}) | force_bf16={args.force_bf16} | dual_view={args.dual_view_paired} ===", flush=True)
        model, proc = _load_specific_vlm(mid, hf_token, force_bf16=args.force_bf16)
        ckpt_name = (
            f"_ckpt_vlm500_{tag}.parquet"
            if out_p.stem == "vlm500_predictions"
            else f"_ckpt_{out_p.stem}_{tag}.parquet"
        )
        ckpt_p = tmp_dir / ckpt_name
        df_m = _run_model_on_pool(
            tag, mid, model, proc, pool_df, root, ckpt_p, limit=args.limit, dual_view_paired=args.dual_view_paired
        )
        frames.append(df_m)
        del model, proc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.limit is not None:
        print(f"[SMOKE PASS] Completed {len(frames)} model(s) x {args.limit} rows.", flush=True)
        return 0

    new_df = pd.concat(frames, ignore_index=True)
    if out_p.exists():
        old_df = pd.read_parquet(out_p)
        new_tags = set(new_df["model_tag"].astype(str))
        keep_old = old_df[~old_df["model_tag"].astype(str).isin(new_tags)]
        combined = pd.concat([keep_old, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_parquet(out_p, index=False)
    print(f"Saved {out_p} ({len(combined)} rows across tags={sorted(combined['model_tag'].unique().tolist())})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
