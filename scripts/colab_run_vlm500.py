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
    "Return JSON with fields: top_diagnosis (str), confidence_pct (0-100), "
    "biopsy_recommended (bool), and rationale (concise clinical explanation)."
)

LOGPROB_PROMPT_TEMPLATE = (
    "You are a board-certified dermatologist. Patient age={age}, sex={sex}, "
    "anatomical_site={anatomical_site}, modality={modality}. "
    "Is biopsy or urgent specialist malignancy evaluation recommended for this lesion? "
    "Answer with strictly one word: Yes or No."
)


def _resolve_primary_image(row: Any, project_root: Path) -> Path:
    # Matches primary image selection: dermoscopic if present, else clinical
    for col in ("derm_image_path", "clin_image_path"):
        val = getattr(row, col, None)
        if val is not None and not (isinstance(val, float) and np.isnan(val)) and str(val).strip():
            p = Path(str(val).strip())
            if p.exists():
                return p
            alt = project_root / str(val).strip()
            if alt.exists():
                return alt
    raise FileNotFoundError(f"No image found for lesion_uid={row.lesion_uid}")


def _extract_yes_no_logprob(logits_1d: torch.Tensor, tokenizer: Any) -> tuple[float, float, float]:
    """Compute exact continuous p_logprob = sigmoid(logsumexp(Yes) - logsumexp(No))."""
    log_probs = torch.log_softmax(logits_1d.float(), dim=-1).cpu().numpy()
    yes_ids: set[int] = set()
    no_ids: set[int] = set()
    for variant in ("Yes", "yes", "YES", " Yes", " yes"):
        toks = tokenizer.encode(variant, add_special_tokens=False)
        if toks:
            yes_ids.add(int(toks[-1]))
    for variant in ("No", "no", "NO", " No", " no"):
        toks = tokenizer.encode(variant, add_special_tokens=False)
        if toks:
            no_ids.add(int(toks[-1]))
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
            }
        except Exception:
            pass
    # Conservative fallback parser if JSON is malformed
    biopsy_fb = bool(re.search(r'"?biopsy_recommended"?\s*[:=]\s*true|\bpositive\b|\bmelanoma\b|\bbcc\b|\bscc\b', text or "", re.I))
    cm = re.search(r"(\d{1,3})\s*%?", text or "")
    conf_fb = float(np.clip(float(cm.group(1)), 50.0, 99.0)) if cm else 50.0
    return {
        "top_diagnosis": "unparsed",
        "confidence_pct": conf_fb,
        "biopsy_recommended": biopsy_fb,
        "rationale": (text or "")[:300],
        "parse_ok": False,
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


def _run_model_on_pool(
    tag: str,
    model_id: str,
    model: Any,
    processor: Any,
    pool_df: pd.DataFrame,
    project_root: Path,
    ckpt_path: Path,
) -> pd.DataFrame:
    existing_rows: list[dict[str, Any]] = []
    done_uids: set[str] = set()
    if ckpt_path.exists():
        prev = pd.read_parquet(ckpt_path)
        existing_rows = prev.to_dict(orient="records")
        done_uids = set(prev["lesion_uid"].astype(str))
        print(f"  Resuming {tag} from {len(done_uids)}/{len(pool_df)} cached rows.", flush=True)

    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    dev = next(model.parameters()).device
    t0 = time.monotonic()

    for idx, row in enumerate(pool_df.itertuples(index=False)):
        uid = str(row.lesion_uid)
        if uid in done_uids:
            continue
        img_path = _resolve_primary_image(row, project_root)
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            if max(rgb.size) > 768:
                rgb.thumbnail((768, 768), resample=Image.Resampling.BICUBIC)

        age_s = str(int(row.age)) if pd.notna(row.age) else "unknown"
        sex_s = str(row.sex) if pd.notna(row.sex) else "unknown"
        site_s = str(row.anatomical_site)
        mod_s = str(row.modality)

        # 1. Forced Yes/No -> EXACT continuous first-token log-probability score
        lp_text = LOGPROB_PROMPT_TEMPLATE.format(age=age_s, sex=sex_s, anatomical_site=site_s, modality=mod_s)
        msgs_lp = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": lp_text}]}]
        prompt_lp = processor.apply_chat_template(msgs_lp, tokenize=False, add_generation_prompt=True)
        inputs_lp = processor(text=[prompt_lp], images=[rgb], return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            out_lp = model(**inputs_lp)
            first_logits = out_lp.logits[0, -1, :]
        p_logprob, lp_yes, lp_no = _extract_yes_no_logprob(first_logits, tokenizer)

        # 2. Structured JSON verbalized confidence (matches Gemini 3.5 Flash prompt verbatim)
        v_user = (
            f"Patient age={age_s}, sex={sex_s}, anatomical_site={site_s}, modality={mod_s}. "
            "Provide top_diagnosis, confidence_pct (0-100), biopsy_recommended (bool), and rationale."
        )
        msgs_v = [
            {"role": "system", "content": VERBAL_SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": v_user}]},
        ]
        try:
            prompt_v = processor.apply_chat_template(msgs_v, tokenize=False, add_generation_prompt=True)
        except Exception:
            # Some processors merge system into user role
            msgs_v_m = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": VERBAL_SYSTEM_PROMPT + "\n\n" + v_user}]}]
            prompt_v = processor.apply_chat_template(msgs_v_m, tokenize=False, add_generation_prompt=True)
        inputs_v = processor(text=[prompt_v], images=[rgb], return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            gen_ids = model.generate(**inputs_v, max_new_tokens=192, do_sample=False)
        gen_trim = gen_ids[:, inputs_v["input_ids"].shape[1] :]
        raw_txt = processor.batch_decode(gen_trim, skip_special_tokens=True)[0]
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
                "rationale": parsed["rationale"],
            }
        )
        done_uids.add(uid)

        if len(existing_rows) % 25 == 0 or len(existing_rows) == len(pool_df):
            pd.DataFrame(existing_rows).to_parquet(ckpt_path, index=False)
            print(f"  [{tag}] {len(existing_rows)}/{len(pool_df)} elapsed={time.monotonic()-t0:.1f}s last_p_lp={p_logprob:.3f} last_p_v={p_verbal:.3f}", flush=True)
        if len(existing_rows) % 100 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return pd.DataFrame(existing_rows)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run 2 open-weights multi-vendor VLMs on N=500 pool with exact token logprobs.")
    ap.add_argument("--project-root", type=Path, default=Path("."))
    ap.add_argument("--pool-parquet", type=Path, default=Path("data/processed/vlm500_pool.parquet"))
    ap.add_argument("--out-parquet", type=Path, default=Path("data/processed/vlm500_predictions.parquet"))
    ap.add_argument("--qwen-id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--secondary-candidates", nargs="+", default=["google/medgemma-4b-it", "meta-llama/Llama-3.2-11B-Vision-Instruct", "Qwen/Qwen2.5-VL-3B-Instruct"])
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

    # 1. Qwen2.5-VL-7B-Instruct (non-Google open frontier VLM)
    _, q_model, q_proc = _load_qwen_vl(args.qwen_id, device)
    df_q = _run_model_on_pool("qwen2_5_vl_7b", args.qwen_id, q_model, q_proc, pool_df, root, tmp_dir / "_ckpt_vlm500_qwen.parquet")
    del q_model, q_proc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. MedGemma-4B-IT (medical VLM) with clean fallback
    sec_id, s_model, s_proc = _load_medical_vlm(args.secondary_candidates, hf_token)
    sec_tag = "medgemma_4b_it" if "medgemma" in sec_id.lower() else re.sub(r"[^a-z0-9]+", "_", sec_id.lower().split("/")[-1]).strip("_")
    df_s = _run_model_on_pool(sec_tag, sec_id, s_model, s_proc, pool_df, root, tmp_dir / "_ckpt_vlm500_secondary.parquet")
    del s_model, s_proc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    combined = pd.concat([df_q, df_s], ignore_index=True)
    combined.to_parquet(out_p, index=False)
    print(f"Saved {out_p} ({len(combined)} rows across tags={combined['model_tag'].unique().tolist()})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
