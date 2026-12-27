from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp
from sklearn.metrics import roc_auc_score

# ==============================================================================
# Nature Communications Phase 2 (Run 2) — Matched-Budget Tier-A Rank-16 LoRA
# Fine-Tuning of google/medgemma-4b-it (STRICT 0% External Tier-B Leakage!)
#
# - Training: exact 5,287 Tier-A training lesions (asserts 0 Tier-B rows!)
# - Validation temperature scaling: exact 746 overlap-free biopsy-proven Tier-A val rows
# - Evaluation: VLM-500 (N=500, incl. untouched external Tier-B n=303 & FST IV-VI n=218)
#   using the exact unified 6-variant P1_mal_aligned Yes/No log-odds readout.
# ==============================================================================

TIER_A_DS = {"milk10k", "bald", "derm7pt", "pad_ufes_20"}
TIER_B_DS = {"mra_midas", "ddi", "ddi2"}

P1_PROMPT = (
    "You are a board-certified dermatologist. Patient age={age}, sex={sex}, "
    "anatomical_site={anatomical_site}, modality={modality}. "
    "Based on the visual morphology and patient context, is this skin lesion "
    "histopathologically malignant (skin cancer, including melanoma, basal cell carcinoma, "
    "squamous cell carcinoma, or actinic keratosis/intraepidermal carcinoma) rather than benign? "
    "Answer with strictly one word: Yes or No."
)


def _resolve_img(row: Any, data_root: Path) -> Optional[Path]:
    for col in ("derm_image_path", "clin_image_path"):
        val = getattr(row, col, None)
        if val is not None and not (isinstance(val, float) and np.isnan(val)) and str(val).strip():
            s = str(val).strip()
            p = Path(s)
            for cand in (
                p,
                data_root / s,
                data_root / "vlm500_imgs" / p.name,
                Path("/content/vlm500_imgs") / p.name,
                data_root / "data" / "raw" / p.name,
            ):
                if cand.exists():
                    return cand
    return None


def _extract_yes_no_6var(logits_1d: torch.Tensor, tokenizer: Any) -> tuple[float, float, float, float]:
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


def _build_single_input(processor: Any, rgb: Image.Image, row: Any, dev: torch.device):
    age_s = str(int(row.age)) if pd.notna(row.age) else "unknown"
    sex_s = str(row.sex) if pd.notna(row.sex) else "unknown"
    site_s = str(row.anatomical_site)
    mod_s = str(row.modality)
    txt = P1_PROMPT.format(age=age_s, sex=sex_s, anatomical_site=site_s, modality=mod_s)
    msgs = [{"role": "user", "content": [{"type": "image", "image": rgb}, {"type": "text", "text": txt}]}]
    prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return processor(text=prompt, images=[rgb], return_tensors="pt").to(dev)


def _eval_df(model: Any, processor: Any, df: pd.DataFrame, data_root: Path, max_side: int = 448) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    dev = next(model.parameters()).device
    ps, lpy, lpn, masses = [], [], [], []
    with torch.inference_mode():
        for r in df.itertuples(index=False):
            ip = _resolve_img(r, data_root)
            if ip is None:
                raise FileNotFoundError(f"Missing image for {r.lesion_uid}")
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
                if max(rgb.size) > max_side:
                    rgb.thumbnail((max_side, max_side), resample=Image.Resampling.BICUBIC)
            inp = _build_single_input(processor, rgb, r, dev)
            try:
                out = model(**inp, use_cache=False, logits_to_keep=1)
            except TypeError:
                out = model(**inp, use_cache=False)
            p, y_lp, n_lp, m = _extract_yes_no_6var(out.logits[0, -1, :], tok)
            ps.append(p)
            lpy.append(y_lp)
            lpn.append(n_lp)
            masses.append(m)
            del out, inp
    return np.asarray(ps), np.asarray(lpy), np.asarray(lpn), np.asarray(masses)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tier-A Rank-16 LoRA Fine-Tuning of MedGemma-4B-IT (Zero Tier-B Leakage).")
    ap.add_argument("--project-root", type=Path, default=Path("."))
    ap.add_argument("--master-parquet", type=Path, default=Path("data/processed/master_index_clean_eval.parquet"))
    ap.add_argument("--pool-parquet", type=Path, default=Path("data/processed/vlm500_pool.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/natcomm_phase2"))
    ap.add_argument("--model-id", type=str, default="google/medgemma-4b-it")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-train", type=int, default=None, help="Optional cap for smoke testing.")
    ap.add_argument("--dry-run", action="store_true", help="Verify Tier-A firewall and split counts locally without GPU.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    root = args.project_root.resolve()
    mi_p = args.master_parquet if args.master_parquet.is_absolute() else root / args.master_parquet
    pool_p = args.pool_parquet if args.pool_parquet.is_absolute() else root / args.pool_parquet
    mi = pd.read_parquet(mi_p)
    pool500 = pd.read_parquet(pool_p)

    # STRICT LODO FIREWALL: Train strictly on Tier-A split == 'train' (0% Tier-B!)
    train_df = mi[mi["split"] == "train"].copy()
    assert set(train_df["source_dataset"].unique()).issubset(TIER_A_DS), "LEAKAGE ERROR: Tier-B found in train!"
    assert not (set(train_df["source_dataset"].unique()) & TIER_B_DS), "LEAKAGE ERROR: Tier-B in train!"

    val_df = mi[
        (mi["split"] == "val")
        & (mi["biopsy_proven"] == True)  # noqa: E712
        & (mi["anatomical_domain"] != "OUT_OF_SCOPE_NAIL_MUCOSAL")
    ].copy()
    ov_p = root / "data" / "processed" / "dermfm_pretraining_overlaps.json"
    if ov_p.exists():
        ov_uids = set(json.loads(ov_p.read_text()).get("flagged_eval_lesion_uids", []))
        val_df = val_df[~val_df["lesion_uid"].astype(str).isin(ov_uids)].copy()
    if "is_pretraining_overlap" in val_df.columns:
        val_df = val_df[~val_df["is_pretraining_overlap"].fillna(False).astype(bool)].copy()
    assert set(val_df["source_dataset"].unique()).issubset(TIER_A_DS), "LEAKAGE ERROR: Tier-B found in val!"

    # Assert zero patient overlap between train/val and VLM-500 test pool
    assert len(set(train_df["patient_uid"]) & set(pool500["patient_uid"])) == 0, "Patient overlap train vs VLM-500!"
    assert len(set(val_df["patient_uid"]) & set(pool500["patient_uid"])) == 0, "Patient overlap val vs VLM-500!"

    if args.dry_run:
        print(
            f"[DRY-RUN PASS] STRICT LODO VERIFIED: train={len(train_df)} (0 Tier-B), "
            f"val_biopsy_inscope={len(val_df)} (0 Tier-B), vlm500={len(pool500)}, "
            f"patient_overlap=0.",
            flush=True,
        )
        return 0

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8:
        raise RuntimeError("Ampere+ CUDA GPU required for native bfloat16 LoRA MedGemma-4B.")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    hf_token = os.environ.get("HF_TOKEN")
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model_id} in strict native bfloat16 for Rank-{args.lora_r} Tier-A LoRA...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_id, token=hf_token)
    try:
        base_model = AutoModelForImageTextToText.from_pretrained(
            args.model_id, dtype=torch.bfloat16, device_map="auto", token=hf_token
        )
    except TypeError:
        base_model = AutoModelForImageTextToText.from_pretrained(
            args.model_id, torch_dtype=torch.bfloat16, device_map="auto", token=hf_token
        )
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    yes_id = int(tok.encode("Yes", add_special_tokens=False)[0])
    no_id = int(tok.encode("No", add_special_tokens=False)[0])
    assert yes_id != no_id
    dev = next(model.parameters()).device

    if args.limit_train is not None:
        train_df = train_df.head(args.limit_train).copy()

    # Pre-resolve image paths so missing files fail fast
    valid_rows = []
    for r in train_df.itertuples(index=False):
        ip = _resolve_img(r, root)
        if ip is not None:
            valid_rows.append((r, ip))
    print(f"Resolved {len(valid_rows)}/{len(train_df)} Tier-A training images.", flush=True)
    assert len(valid_rows) >= (10 if args.limit_train else 4000), "Too few resolved training images!"

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )
    total_opt_steps = max(1, (len(valid_rows) * args.epochs) // args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=args.lr * 0.05)

    best_val_auc = -1.0
    best_adapter_dir = out_dir / "medgemma4b_tierA_lora_best"
    rng = np.random.default_rng(args.seed)
    t0 = time.monotonic()

    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(valid_rows))
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        for step_i, idx in enumerate(order, start=1):
            r, ip = valid_rows[int(idx)]
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
                if max(rgb.size) > args.max_side:
                    rgb.thumbnail((args.max_side, args.max_side), resample=Image.Resampling.BICUBIC)
            inp = _build_single_input(processor, rgb, r, dev)
            try:
                out = model(**inp, use_cache=False, logits_to_keep=1)
            except TypeError:
                out = model(**inp, use_cache=False)
            pair_logits = out.logits[0, -1, [no_id, yes_id]].float().unsqueeze(0)
            target = torch.tensor([int(r.malignancy_binary)], dtype=torch.long, device=dev)
            loss = F.cross_entropy(pair_logits, target) / args.grad_accum
            loss.backward()
            run_loss += float(loss.item() * args.grad_accum)
            del out, inp, pair_logits, loss

            if step_i % args.grad_accum == 0 or step_i == len(valid_rows):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step_i % 500 == 0 or step_i == len(valid_rows):
                print(
                    f"  [Ep {ep}/{args.epochs}] {step_i}/{len(valid_rows)} loss={run_loss/step_i:.4f} elapsed={time.monotonic()-t0:.1f}s",
                    flush=True,
                )

        # Evaluate on Tier-A biopsy-proven validation split
        val_sub = val_df.head(50) if args.limit_train is not None else val_df
        vp, vlpy, vlpn, _ = _eval_df(model, processor, val_sub, root, max_side=args.max_side)
        val_auc = float(roc_auc_score(val_sub["malignancy_binary"].to_numpy(int), vlpy - vlpn))
        print(f"  [Ep {ep}] Tier-A Val AUROC = {val_auc:.4f} (best={best_val_auc:.4f})", flush=True)
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            model.save_pretrained(best_adapter_dir)

    # Reload best LoRA checkpoint, fit temperature scaling on Tier-A val, evaluate full VLM-500
    from peft import PeftModel

    del model, base_model
    torch.cuda.empty_cache()
    try:
        base_reload = AutoModelForImageTextToText.from_pretrained(
            args.model_id, dtype=torch.bfloat16, device_map="auto", token=hf_token
        )
    except TypeError:
        base_reload = AutoModelForImageTextToText.from_pretrained(
            args.model_id, torch_dtype=torch.bfloat16, device_map="auto", token=hf_token
        )
    best_model = PeftModel.from_pretrained(base_reload, best_adapter_dir).eval()

    val_sub = val_df.head(50) if args.limit_train is not None else val_df
    _, vlpy, vlpn, _ = _eval_df(best_model, processor, val_sub, root, max_side=args.max_side)
    z_val = vlpy - vlpn
    y_val = val_sub["malignancy_binary"].to_numpy(int)

    def _val_nll(T: float) -> float:
        q = np.clip(expit(z_val / T), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_val * np.log(q) + (1 - y_val) * np.log(1 - q)))

    t_star = float(minimize_scalar(_val_nll, bounds=(0.1, 10.0), method="bounded").x)
    print(f"Fitted Tier-A val temperature T* = {t_star:.4f} (n_val={len(val_sub)}, val_auroc={best_val_auc:.4f})", flush=True)

    eval_pool = pool500.head(20) if args.limit_train is not None else pool500
    p500, lpy500, lpn500, mass500 = _eval_df(best_model, processor, eval_pool, root, max_side=args.max_side)
    z500 = lpy500 - lpn500
    p500_cal = expit(z500 / t_star)

    out_df = pd.DataFrame({
        "model_tag": "medgemma_4b_it_tierA_lora",
        "model_id": args.model_id,
        "lesion_uid": eval_pool["lesion_uid"].astype(str).tolist(),
        "p_P1_raw": p500,
        "p_P1_cal": p500_cal,
        "logp_yes_P1": lpy500,
        "logp_no_P1": lpn500,
        "mass_P1": mass500,
        "val_t_star": t_star,
        "model_dtype": "torch.bfloat16",
    })
    out_p = out_dir / "vlm500_natcomm_lora_medgemma4b.parquet"
    out_df.to_parquet(out_p, index=False)

    y500 = eval_pool["malignancy_binary"].to_numpy(int)
    tb_m = eval_pool["source_dataset"].isin(TIER_B_DS).to_numpy()
    summary = {
        "n_train_tier_a": len(valid_rows),
        "n_val_tier_a": len(val_sub),
        "best_val_auroc": best_val_auc,
        "val_t_star": t_star,
        "vlm500_overall_auroc": float(roc_auc_score(y500, p500_cal)),
        "vlm500_tier_b_auroc": float(roc_auc_score(y500[tb_m], p500_cal[tb_m])) if tb_m.sum() > 0 and len(np.unique(y500[tb_m])) == 2 else None,
        "median_mass_P1": float(np.median(mass500)),
    }
    (out_dir / "vlm500_natcomm_lora_medgemma4b_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved LoRA MedGemma-4B results:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
