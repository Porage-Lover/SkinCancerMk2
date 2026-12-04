# SkinCancerMk2 v2 — Low-Level Architecture & Agent Handoff

> **Target Consumer:** Autonomous Coding Agent (`agy cli`)
> **Objective:** Build a publication-grade, modality-aware, safety-guaranteed clinical decision support framework using publicly accessible online datasets, paired with an integrated between-subject Human-First 4-arm clinician reader study portal.
> **Compute Environment:** Local Apple Silicon M4 Pro (24 GB unified memory, `MPS`) for engineering, data indexing, FAISS/RAG, conformal calibration, and UI; Google Colab Pro (`CUDA` A100/L4) for vision-backbone training and batch benchmarking.

---

## 1. Non-Negotiable Engineering Invariants (Read Before Editing)

Violating any invariant below breaks mathematical validity, dataset integrity, or trial biostatistics:

1. **Retired Generative Progression:** `controlnet_prog.py`, `/api/simulate`, and heuristic `abcde_math.py` are permanently retired (preserved only in git tag `legacy-v1-archive`). Do not reintroduce diffusion progression or heuristic ABCDE scoring into the clinical inference API.
2. **Deterministic 3-Way Anatomical Routing:** Never accept an independent `is_acral` boolean or unvalidated `anatomical_domain` override from the client. Derive `anatomical_domain` strictly from `anatomical_site`:
   - `palm`, `sole` -> `ACRAL_GLABROUS` (routes to `BRAAFFHead` when dermoscopy is present)
   - `subungual`, `mucosal` -> `OUT_OF_SCOPE_NAIL_MUCOSAL` (forces immediate `OUT_OF_SCOPE_SPECIALIST_REFERRAL` abstention; never passed to `Derm7ptHead`, `BRAAFFHead`, or conformal prediction)
   - All other cutaneous sites (`torso`, `head_neck`, `upper_extremity`, `lower_extremity`, `anogenital_cutaneous`, `other_cutaneous`) -> `NON_ACRAL_CUTANEOUS` (routes to `Derm7ptHead` when dermoscopy is present)
3. **Strict Skin-Tone Schema Isolation & Anti-Shortcut Rule:** Never map MILK10k's inverted `0` (very dark) to `5` (very light) scale onto clinician-graded Fitzpatrick skin types (`1..6`). Keep them in separate nullable columns (`fst_clinician`, `milk_tone_inverted`). **Never pass `fst_clinician`, `fst_stratum`, or `milk_tone_inverted` into `DualViewFusionNet` classifier inputs** (prevents MILK10k-vs-PAD-UFES-20 dataset-source shortcut learning); reserve `fst_clinician` strictly for downstream conformal calibration, FAISS stratum filtering (only where available), and equity audits. Never infer FST from border CIELAB luminance.
4. **LODO External Validation, Vignette-Cropped Dedup & Biopsy-Proven Evaluation:**
   - Keep Tier B external datasets (`mra_midas`, `ddi`, `ddi2`) **100% out of `train`** (Leave-One-Dataset-Out zero-shot external evaluation and calibration only).
   - Auto-crop dark circular dermatoscope vignettes before computing `phash`. Deduplicate **within-modality only** (`derm-to-derm`, `clin-to-clin`) via `phash <= 6` OR (`DINOv2 cosine > 0.97` with matching non-null `anatomical_site` and `sex`).
   - Enforce two hard assertions on connected components: (a) **no connected component merges `> 1` distinct explicit `patient_uid` within the same `source_dataset`**, and (b) synthetic components lacking explicit IDs have size `<= 20`.
   - Split Tier A patient groups via `StratifiedGroupKFold(n_splits=20)` mapped `12/2/3/3` (`60/10/15/15` for `train/val/cal/test`), stratified on `(source_dataset, malignancy_binary)`. Enforce `biopsy_proven == True` on every row entering `cal` and primary `test` (mark unbiopsied rows landing in `cal`/`test` folds as `unbiopsied_aux`—never move them to `train`).
   - Cross-filter all evaluation splits against DermFM-Zero's `data_deduplication/results/` pretraining overlap lists before reporting benchmarks.
5. **ROI-Scoped Blur QC, Empty-Mask Guard & Soft Shortcut Warnings:**
   - Compute Laplacian blur variance strictly inside the MedSAM lesion ROI expanded by a 15% perilesional rim (so BALD's privacy-blurred palmar/plantar margins pass). Never fall back to Otsu thresholding if MedSAM fails; return an empty mask (`mask_area_ratio == 0.0`) instead.
   - Reserve hard `RETAKE_REQUIRED` strictly for degenerate masks (`mask_area_ratio < 0.005`, `mask_area_ratio > 0.95`) and severe ROI blur (`not np.isfinite(sigma_roi_sq)` or `sigma_roi_sq < tau_blur[modality]`).
   - Treat high `p_pen_ink`, `p_gel_water_drop`, `p_ruler` (masked until Tier B), and `p_hair` as `SHORTCUT_ARTIFACT_WARNING` (logged and surfaced to the clinician/RAG, never hard-dropped during benchmarks so biopsied lesions marked with surgical ink are not systematically discarded).
6. **Modality-Separated Label-Conditional Mondrian Conformal Safety:**
   - Keep `PAIRED`, `DERMOSCOPIC`, and `CLINICAL` strictly separate in conformal keys to preserve exchangeability (never pool `PAIRED` and single-view `DERMOSCOPIC`).
   - In Tier A (where dermoscopy lacks clinician FST), calibrate by `(modality, anatomical_domain)` on dermoscopy/paired (`PAIRED|NON_ACRAL_CUTANEOUS`, `DERMOSCOPIC|NON_ACRAL_CUTANEOUS`, `DERMOSCOPIC|ACRAL_GLABROUS`) and by `(CLINICAL, FST)` on clinical (`CLINICAL|FST_I_III_NON_ACRAL`, `CLINICAL|FST_IV_VI_NON_ACRAL`, `CLINICAL|UNKNOWN_FST_NON_ACRAL`, `CLINICAL|ACRAL_GLABROUS`). Activate FST-stratified dermoscopy/paired buckets (`PAIRED|FST_*`, `DERMOSCOPIC|FST_*`) only when `MRA-MIDAS` is ingested (`fst_stratified_dermoscopy_enabled=True`).
   - Compute `q_hat_{g,1}` strictly on malignant `cal` samples at `alpha_fn` and `q_hat_{g,0}` strictly on benign `cal` samples at `alpha_fp` using `np.quantile(scores, level, method="higher")` after clamping `level > 1.0` (when `n_{g,1} < ceil(1 / alpha_fn) - 1`) to `1.0`. Never shrink a minority/hard subgroup quantile toward a majority quantile. Never enforce abstention-rate parity.
   - For rare dark-skin/acral external strata where a 15% split yields `n_{g,1} < 19`, use **5-fold Label-Conditional Cross-Conformal (CV+)** or a dedicated **50% cal / 50% test** patient-grouped split on the external cohort so `n_{g,1} >= 20`, reporting exact `n_{g,1}` and referral burden alongside coverage.
7. **Dermoscopy-Only Concept Heads & Out-of-Fold Platt Calibration:**
   - Feed `Derm7ptHead` and `BRAAFFHead` strictly from `derm_cls_feat`. Whenever `x_derm is None` (`CLINICAL` modality), short-circuit to `checklist_used = "NONE_CLINICAL_ONLY"` and `concepts = []`.
   - Calibrate concepts via **out-of-fold Platt Scaling** (replacing 1D Isotonic Regression) and save **500 bootstrapped Platt calibrators** `(a_m, b_m)` fit offline on `val`/OOF logits to emit calibrated 95% CIs at test time.
8. **Whitened Retrieval, FST-Filter Transparency & macOS FAISS Safety:**
   - Call `faiss.omp_set_num_threads(1)` at backend startup before loading any FAISS index.
   - Strip `idx == -1` sentinel padding before checking `< 3` valid neighbors.
   - Filter FAISS strictly by `(modality, anatomical_domain)` first; apply `fst_stratum` filtering only when that modality's reference bank actually carries clinician FST labels, returning `fst_filter_applied: bool` transparently. Calibrate cutoffs per backbone on `cal` as the empirical 10th percentile of within-stratum top-3 similarities after whitening `z_joint`.
9. **Between-Subject Human-First Trial Lock:**
   - Assign **one single arm per clinician** for their entire 40-case balanced block (zero within-session arm interleaving) drawn from a `V = 120` biopsy-proven master pool partitioned into 3 balanced blocks of `K = 40` cases.
   - Enforce an immutable SQLite write on `submit_initial` before `reveal_ai` returns any payload (`403` before `submit_initial`; `409` on duplicate submit). For `ARM1_UNAIDED`, auto-commit `final_json = initial_json` inside `submit_initial` so unaided readers advance in one click.

---

## 2. Target Repository Layout

```text
SkinCancerMk2/
├── third_party/
│   └── DermFM-Zero/                 # Cloned repo (bundled open_clip fork + data_deduplication)
├── backend/
│   ├── __init__.py
│   ├── main.py                      # Mounts /health (Ticket 1); /api/analyze, /api/scribe (Ticket 5); /api/study (Ticket 6)
│   ├── requirements.txt             # Clean v2 Python 3.12 dependencies
│   ├── core/
│   │   ├── dependencies.py          # Singleton ModelRegistry (MPS -> CUDA -> CPU, backbone swap)
│   │   ├── inference_lock.py        # Serialized heavy inference lock for local MPS
│   │   └── schemas.py               # Strict Pydantic v2 contracts (source of truth)
│   ├── models/
│   │   ├── backbone_adapter.py      # Unified wrapper (DermFM-Zero, DermLIP-PanDerm, DINOv2)
│   │   ├── dual_stream.py           # Modality-dropout Dual-View + 4-Token Tabular Fusion (masked mean-pool)
│   │   ├── qc_artifact_gate.py      # Guarded ROI blur + MONET/artifact MLP (soft shortcut warnings)
│   │   ├── concept_head.py          # Derm7ptHead + BRAAFFHead (derm-only) + OOF Platt bootstrap CIs
│   │   └── medsam_xai.py            # MedSAM lesion ROI segmentation + overlay PNG (zero Otsu fallback)
│   ├── services/
│   │   ├── conformal_referral.py    # Modality-separated Label-Conditional Mondrian + CV+ engine
│   │   ├── phenotype_retrieval.py   # Whitened FAISS retrieval + FST-availability-aware filtering
│   │   ├── rag_scribe.py            # Structured-input-only + chunk-allowlisted deterministic verifier
│   │   └── study_store.py           # SQLite WAL audit store + 3-block stratified session scheduler
│   ├── api/
│   │   ├── analyze.py               # Full gated pipeline returning AnalyzeResponse
│   │   ├── scribe.py                # Enforces ScribeReport JSON schema + fallback
│   │   └── study.py                 # Human-First 4-Arm reader study endpoints
│   └── tests/                       # Unit + invariant tests
├── frontend/
│   ├── index.html
│   ├── package.json
│   └── src/
│       ├── App.tsx
│       ├── views/
│       │   ├── WorkbenchView.tsx    # Research workbench (dual/single upload, backbone toggle)
│       │   └── ReaderStudyView.tsx  # Blinded Human-First study workflow UI
│       └── components/              # QCBadge, ConceptChart, ConformalBanner, EvidenceCards
├── data/
│   ├── raw/                         # milk10k/, bald/, derm7pt/, pad_ufes_20/, mra_midas/, ddi/, ddi2/
│   ├── processed/                   # master_index.parquet, conformal_quantiles.json, retrieval_cutoffs.json
│   ├── evidence_bank/               # faiss_<backbone>.index + evidence_meta.sqlite
│   ├── weights/                     # medsam_vit_b.pth + dual_stream, qc_gate, concept_head checkpoints
│   ├── reference_docs/              # NCCN / AAD PDF guidelines
│   ├── chroma_db/                   # Chunked guideline vector store
│   ├── study_cache/                 # Pre-computed Arm 2/3/4 payloads per master pool case_id
│   └── study.db                     # SQLite WAL database for reader study sessions
├── docs/
│   └── AGENT_HANDOVER_V2.md         # This specification
├── run_server.py
└── scripts/
    ├── ingest_guidelines.py         # ChromaDB NCCN/AAD PDF ingestion
    ├── download_public_data.py      # Tier A fetchers + Tier B plug-in hooks
    ├── build_master_index.py        # Unified Parquet + vignette-cropped dedup + LODO + 20-fold splits
    ├── train_multiview.py           # Colab Pro training (all 3 backbones + QC + concepts)
    ├── calibrate_conformal.py       # Modality-separated Mondrian / CV+ quantiles + Pareto CSVs
    ├── build_evidence_bank.py       # Whitened FAISS indexes + per-backbone 10th-pct cutoffs
    ├── precompute_study_cache.py    # Pre-generates Arm 2 (Frontier VLM) / Arm 3 / Arm 4 payloads
    └── run_paper_benchmarks.py      # Outputs TRIPOD+AI tables (AUROC, ECE, Brier, DCA, Pareto)
```

---

## 3. Online Dataset Ingestion & Unified Parquet Contract

Start Phases 1–2 immediately on **Tier A** (`train/val/cal/test` internal development); keep **Tier B** (`MRA-MIDAS`, `DDI`, `DDI-2`) strictly **out of `train`** as LODO external calibration/evaluation cohorts once academic access clears:

| Tier | Dataset | Modality | Online Source / Identifier | Role & Auth Notes |
|---|---|---|---|---|
| **A (Train/Int)** | **MILK10k** | `paired` (`clin` + `derm`) | ISIC Archive DOI `10.34970/648456` (10,480 imgs) + Benchmark `10.34970/262082` | Core 11-class dual-view training (`bcc`, `nv`, `bkl`, `sccka`, `mel`, `akiec`, `df`, `inf`, `vasc`, `ben_oth`, `mal_oth`) + 7 MONET labels + `milk_tone_inverted` (`0..5`). |
| **A (Train/Int)** | **BALD** | `dermoscopic` (Acral) | ISIC Archive DOI `10.34970/669187` (666 imgs) + `github.com/kittler/BALD` | Acral glabrous BRAAFF concept training & acral conformal calibration. |
| **A (Train/Int)** | **Derm7pt** | `paired` (`clin` + `derm`) | SFU Archive `derm.cs.sfu.ca` (CC BY-NC-ND 4.0) | Non-acral 7-point dermoscopic concept training. Auth via `DERM7PT_USER`/`DERM7PT_PASS` or local zip path. |
| **A (Train/Int)** | **PAD-UFES-20** | `clinical` (Smartphone) | Mendeley DOI `10.17632/zr7vgbcyr2.1` / Kaggle | Smartphone clinical triage & tabular fusion (`fst_clinician` present on subset of ~579/1,373 patients; ~58.4% biopsy-proven, 100% cancers biopsied). |
| **B (LODO Ext)** | **MRA-MIDAS** | `paired` (`clin` + `derm`) | Stanford AIMI / Redivis DOI `10.71718/15nz-jv40` | LODO external paired evaluation + unlocks FST-stratified dermoscopy/paired conformal calibration. |
| **B (LODO Ext)** | **DDI & DDI-2** | `clinical` (Macroscopic) | Stanford AIMI (`10.71718/kqee-3z39`, `10.57761/pgwn-6b62`) | LODO external biopsy-proven FST V–VI + Asian equity evaluation/calibration & clinical ruler/marker QC head (`has_ruler_label=True`). |

### `data/processed/master_index.parquet` Schema

- `lesion_uid: str`, `patient_uid: str`, `has_explicit_patient_id: bool`, `source_dataset: str`, `modality: str` (`dermoscopic` | `clinical` | `paired`)
- `derm_image_path: str | null`, `clin_image_path: str | null`
- `age: float | null`, `sex: str`, `anatomical_site: str`, `anatomical_domain: str`
- `fst_clinician: int | null` (`1..6`), `milk_tone_inverted: int | null` (`0..5`)
- `biopsy_proven: bool`, `malignancy_binary: int` (`0 | 1`), `dx_11class: str | null`
- `monet_json: str | null`, `derm7pt_json: str | null`, `braaff_json: str | null`, `has_ruler_label: bool`
- `split: str` (`train` | `val` | `cal` | `test` | `unbiopsied_aux`)

### Deduplication & Splitting Algorithm (`scripts/build_master_index.py`)

1. **Vignette Auto-Crop:** Detect and crop dark circular dermatoscope vignettes/frames before computing `imagehash.phash` and frozen DINOv2 normalized embeddings.
2. **Within-Modality Duplicate Graph:** Link images `(i, j)` **within the same modality only** (`derm-to-derm` or `clin-to-clin`) iff `hamming(phash_i, phash_j) <= 6` OR (`cosine(emb_i, emb_j) > 0.97` AND matching non-null `anatomical_site` and `sex`).
3. **Component Integrity Assertions:** Merge connected components into unified `patient_uid` groups. Assert:
   - **No component merges `> 1` distinct explicit `patient_uid` within the same `source_dataset`** (catches false chaining into explicit IDs).
   - **Every synthetic component (lacking explicit patient IDs) has size `<= 20`.** Fail loudly if violated.
4. **Tier A Splits vs. Tier B LODO:**
   - For Tier A datasets: run `StratifiedGroupKFold(n_splits=20)` stratified on `(source_dataset, malignancy_binary)` grouped by `patient_uid`: folds `0..11 -> train` (60%), `12..13 -> val` (10%), `14..16 -> cal` (15%), `17..19 -> test` (15%).
   - For any Tier A row in `cal` or `test` where `biopsy_proven == False`, reassign `split = "unbiopsied_aux"` (never move it to `train`).
   - For Tier B datasets (`mra_midas`, `ddi`, `ddi2`): **never assign `split = "train"`**; assign only `cal`, `test`, or `unbiopsied_aux` (using patient-grouped 50% `cal` / 50% `test` or 5-fold CV+ so minority strata satisfy `n_{g,1} >= 20`).
5. **Pretraining Contamination Audit:** Cross-filter evaluation rows against `third_party/DermFM-Zero/data_deduplication/results/` lists and save clean-test vs. all-test benchmark subsets.

---

## 4. Low-Level Component Specifications

### 4.1 `backend/models/backbone_adapter.py`

Expose `BackboneAdapter(nn.Module)` with `.preprocess(pil_img) -> Tensor` and `.encode_image(tensor) -> Tuple[Tensor, Tensor]` returning `(cls_feat [B, D], patch_tokens [B, N, D])`:

- `dermfm_zero` (`ViT-L/16`): Clone `https://github.com/SiyuanYan1/DermFM-Zero.git` into `third_party/DermFM-Zero`. Prepend `third_party/DermFM-Zero/src` to `sys.path` before importing `open_clip`; load `hf-hub:redlessone/DermFM-Zero` (requires `HF_TOKEN` after accepting CC BY-NC-ND 4.0 terms on Hugging Face). During batched preprocessing, resize to canonical square resolution (`224x224` or `448x448`) so NaViT patch-and-pack yields uniform `patch_tokens [B, N, D]` and fixed-dimension `cls_feat [B, D]`. Never redistribute merged base weights; save only separate adapter/head checkpoints.
- `dermlip_panderm` (`ViT-B/16`, `224x224`): Load `hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256` via `open_clip`. Enforce `exclude_ham10000_overlap=True` in benchmarks.
- `dinov2_vitb14` (`ViT-B/14`, `224x224`): `timm` DINOv2 vision baseline.
- **Process-Safety Requirement:** Because `third_party/DermFM-Zero/src` shadows `sys.modules["open_clip"]`, verify in Ticket 3 tests that loading `dermfm_zero` followed immediately by `dermlip_panderm` in the same Python process succeeds cleanly (isolating `dermlip_panderm` via `timm`/`transformers` or a worker if the fork diverges).

### 4.2 `backend/models/dual_stream.py` (`DualViewFusionNet`)

- **Inputs:** `x_derm` (`[B, 3, H, W]` optional), `x_clin` (`[B, 3, H, W]` optional), `modality_mask` (`[B, 2]` binary tensor, at least one active), and **4 tabular metadata inputs ONLY**: `age_norm`, `sex_id`, `site_id`, `domain_id` (`fst_clinician` and `milk_tone_inverted` explicitly excluded).
- **Architecture:**
  1. Freeze backbone during warmup (or LoRA `r=8` on last 4 ViT blocks on Colab Pro). Project `cls_feat` `D -> 512` via `Linear + LayerNorm + GELU`.
  2. Add learned modality embeddings `E_derm, E_clin` in $\mathbb{R}^{512}$ to the respective view tokens.
  3. Encode the 4 tabular fields via FT-Transformer-style token embeddings (`[B, 4, 512]`).
  4. Concatenate `[View_Derm_Tok, View_Clin_Tok, Tabular_Tokens] -> [B, 6, 512]` and pass through a 2-layer Pre-LN Transformer Encoder (`nhead=8, dropout=0.15`) using `src_key_padding_mask` derived from `modality_mask` (tabular tokens always unmasked).
  5. **Masked Mean-Pooling:** Pool `[B, 6, 512] -> z_joint [B, 512]` via masked mean-pooling strictly over active (unmasked) tokens, then L2-normalize `z_joint`.
  6. **Modality Dropout (Training Only):** For `paired` samples, randomly drop one image view with `p = 0.35` (always keeping `>= 1` view).
- **Outputs & Dual-Head Consistency:**
  - `z_joint`: L2-normalized `[B, 512]` fusion vector.
  - `logits_11class`: `[B, 11]` trained on MILK10k taxonomy with weighted focal loss; **mask `logits_11class` loss wherever `dx_11class is None`**.
  - `logits_mal`: `[B, 2]` binary malignancy head calibrated post-hoc via Temperature Scaling $T^*$ fit on `val` minimizing NLL. Add hierarchical consistency loss `BCE(p_mal, sum_{c in MALIGNANT_11} softmax(logits_11class)_c)` on 11-class rows during training (`MALIGNANT_11 = {mel, bcc, sccka, akiec, mal_oth}`), and treat temperature-scaled `p_mal` as the single authoritative triage probability.

### 4.3 `backend/models/qc_artifact_gate.py`

Runs first in `/api/analyze`:

1. Call `medsam_xai.segment_lesion_medsam()` to obtain binary lesion mask $M \in \{0, 1\}^{H \times W}$ and `mask_area_ratio`.
2. **Empty/Degenerate Mask Short-Circuit:** If `mask_area_ratio < 0.005` or `mask_area_ratio > 0.95`, return `status = RETAKE_REQUIRED` immediately with `flagged_artifacts = ["invalid_lesion_roi"]`.
3. **ROI-Scoped Blur Gate:** Dilate $M$ by 15% of its equivalent radius to form $M_{\text{roi}}$. Compute `sigma_roi_sq = float(np.var(cv2.Laplacian(gray, cv2.CV_64F)[M_roi == 1]))`. If `not np.isfinite(sigma_roi_sq)` or `sigma_roi_sq < tau_blur[modality]`, return `status = RETAKE_REQUIRED`.
4. **Shortcut-Artifact MLP:** Run `QCArtifactMLP(concat([img_emb, modality_onehot]))` predicting the 7 MONET continuous targets + `p_ruler`.
   - **Tier-A Masking Rule:** Mask `p_ruler` BCE loss wherever `has_ruler_label == False`. Track `ruler_head_trained: bool` in checkpoint metadata; omit `p_ruler` from clinical scoring until Tier B (`DDI-2`) is trained.
   - `DERMOSCOPIC` / `PAIRED`: `q_art = max(p_pen_ink, p_gel_water_drop, p_hair)`
   - `CLINICAL`: `q_art = max(p_pen_ink, p_hair, p_ruler if ruler_head_trained else 0.0)`
   - **Soft Shortcut Policy:** If `q_art >= 0.45` (and ROI blur + mask area passed), return `status = SHORTCUT_ARTIFACT_WARNING` (logged & surfaced to clinician/RAG, never hard-dropped during benchmarks); otherwise return `status = PASS`.

### 4.4 `backend/models/concept_head.py`

Routes strictly on `(modality, anatomical_domain)` using `derm_cls_feat` ONLY:

- If `x_derm is None` (`modality == CLINICAL`): short-circuit to `checklist_used = "NONE_CLINICAL_ONLY"`, `concepts = []`.
- Else if `anatomical_domain == OUT_OF_SCOPE_NAIL_MUCOSAL`: short-circuit to `checklist_used = "NONE_OUT_OF_SCOPE"`, `/api/analyze` returns `OUT_OF_SCOPE_SPECIALIST_REFERRAL`.
- Else if `anatomical_domain == NON_ACRAL_CUTANEOUS` -> `Derm7ptHead`: 7-output sigmoid MLP (`atypical_pigment_network`, `blue_whitish_veil`, `atypical_vascular_structures`, `irregular_streaks`, `irregular_dots_globules`, `irregular_blotches`, `regression_structures`).
- Else (`ACRAL_GLABROUS`) -> `BRAAFFHead`: 6-output sigmoid MLP trained on BALD (`irregular_blotch` +1, `parallel_ridge_pattern` +3, `asymmetry_structures` +1, `asymmetry_colors` +1, `parallel_furrow_pattern` -1, `fibrillar_pattern` -1), computing `braaff_expected_score = sum(w_k * p_k)`.
- **Out-of-Fold Platt Scaling + Bootstrap CIs:** Calibrate each concept logit via **out-of-fold Platt Scaling** on `val`/OOF predictions, and fit **500 bootstrapped Platt calibrators** `(a_{k,m}, b_{k,m})` offline, saving the parameter arrays in the checkpoint to emit empirical 2.5th–97.5th percentile 95% CIs at inference time.

### 4.5 `backend/services/conformal_referral.py`

**Modality-Separated Label-Conditional Mondrian Conformal Engine:**

- **Stratum Key Construction:**
  - Keep `modality` unpooled (`PAIRED`, `DERMOSCOPIC`, `CLINICAL`).
  - For `CLINICAL`, or for `PAIRED`/`DERMOSCOPIC` when `fst_stratified_dermoscopy_enabled == True` (post-`MRA-MIDAS`), set `equity_stratum` to `ACRAL_GLABROUS`, `FST_I_III_NON_ACRAL`, `FST_IV_VI_NON_ACRAL`, or `UNKNOWN_FST_NON_ACRAL`.
  - In Tier A (`fst_stratified_dermoscopy_enabled == False`), `PAIRED` and `DERMOSCOPIC` use `NON_ACRAL_CUTANEOUS` or `ACRAL_GLABROUS` (never creating empty $n=0$ FST buckets).
  - `stratum_key = f"{modality}|{equity_stratum}"`.
- **Exact Finite-Sample Calibration (`fit()` on `split == "cal"` AND `biopsy_proven == True`):**

```python
def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.0
    level = math.ceil((n + 1) * (1.0 - alpha)) / n
    if level > 1.0:
        return 1.0  # Safe small-sample floor; avoids np.quantile ValueError & majority shrinkage
    return float(np.quantile(scores, level, method="higher"))
```

- Malignant scores ($y = 1$): $s_1 = 1.0 - p_{\text{mal}}$; `q_hat_malignant = _finite_sample_quantile(s1_g, alpha_fn)`.
- Benign scores ($y = 0$): $s_0 = p_{\text{mal}}$; `q_hat_benign = _finite_sample_quantile(s0_g, alpha_fp)`.
- **No Majority Shrinkage & Small-Strata Rule:** Never blend a minority stratum's `q_hat_malignant` downward toward `q_global_1`. On rare Tier B / acral external strata with `n_{g,1} < 19` under a 15% split, run 5-fold Label-Conditional Cross-Conformal (CV+) or a 50/50 patient-grouped cal/test split so `n_{g,1} >= 20`, reporting exact `n_{g,1}` and referral burden alongside coverage.
- **Inference (`predict()`):**
  - Include `"malignant"` iff `(1.0 - p_mal) <= q_hat_malignant`.
  - Include `"benign"` iff `p_mal <= q_hat_benign`.
  - `{"benign"} -> LOW_RISK_MONITOR`; `{"malignant"} -> HIGH_RISK_BIOPSY_RECOMMENDED`; `{"benign", "malignant"}` or `set()` -> `CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL`.

### 4.6 `backend/services/phenotype_retrieval.py`

- **macOS Startup Guard:** Call `faiss.omp_set_num_threads(1)` before loading any FAISS index on macOS to prevent `libomp.dylib` duplicate-initialization crashes with PyTorch.
- **Offline Indexing (`scripts/build_evidence_bank.py`):**
  1. Filter `master_index.parquet` strictly to `split == "train"` AND `biopsy_proven == True`.
  2. Fit mean-centering + PCA/ZCA whitening $(\mu_b, W_b)$ on `z_joint` per backbone $b$; L2-normalize whitened vectors and write `faiss.IndexFlatIP(512)` to `data/evidence_bank/faiss_<backbone>.index` + metadata to `data/evidence_bank/evidence_meta.sqlite`.
  3. On `split == "cal"` (`biopsy_proven == True`), query top-3 within-stratum neighbors, strip `idx == -1`, and save the empirical 10th percentile of mean top-3 similarity per backbone to `data/processed/retrieval_cutoffs.json`.
- **Online Query:** Filter strictly by `(modality, anatomical_domain)` first via `faiss.IDSelectorBatch`. Apply `fst_stratum` filtering **only when the target modality's reference bank contains clinician FST labels** (`fst_filter_applied: bool`). Strip all `idx == -1` sentinels before counting valid neighbors; if `< 3` valid neighbors exceed `retrieval_cutoffs[backbone_id]`, return `support_status = INSUFFICIENT_MATCHING_REFERENCE` and `neighbors = []`.

### 4.7 `backend/services/rag_scribe.py`

- Local ChromaDB (`data/chroma_db`) + `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` + Ollama (`llama3.1`) with `format = ScribeReport.model_json_schema()`.
- Receives only structured `AnalyzeResponse` JSON (excluding base64 images) + top-4 reranked NCCN/AAD guideline chunks.
- **Normalized Deterministic Verifier:**
  1. Verify every `citation.chunk_id` exists in the retrieved chunk map and `normalize_ws(citation.verbatim_excerpt) in normalize_ws(chunk_text)`.
  2. Before checking numeric grounding in `evidence_summary_bullets`:
     - Strip 4-digit publication years (`\b(?:19|20)\d{2}\b`, covering 2019 `aad-melanoma.pdf`), guideline versions (`\bv\d+(?:\.\d+)+\b`), and section/page/table tokens (`(?:Sec\.?|Section|Table|Fig\.?|p\.|pp\.)\s*\d+(?:\.\d+)*`).
     - Normalize percentage tokens (`71.2% -> 0.712`).
     - Whitelist structural constants (`0.95`, `95`, `alpha_fn`, `alpha_fp`, `k=3`, `3`, integer `n_cal_*` counts).
     - Assert every remaining numeric token matches **either** a numeric field in `AnalyzeResponse` (`±1e-2`) **or** a numeric token appearing verbatim in the retrieved top-4 guideline chunks (allowing clinical guideline margins/thicknesses such as `1.0 cm`, `5 mm`, `0.8 mm`).
  3. On any verification failure or Ollama timeout, set `used_deterministic_fallback = True` and return a deterministic Python-rendered `ScribeReport` citing the exact retrieved excerpts.

### 4.8 `backend/api/study.py` & `backend/services/study_store.py`

- **SQLite WAL Schema (`data/study.db`):**
  - `participants(session_id PK, participant_code UNIQUE, clinician_tier, years_experience, uses_dermoscopy, assigned_arm, block_id, created_at)`
  - `case_assignments(session_id, seq_idx, case_id, UNIQUE(session_id, seq_idx))`
  - `trial_responses(session_id, case_id, case_opened_at, initial_submitted_at, initial_json, ai_revealed_at, final_submitted_at, final_json, PRIMARY KEY(session_id, case_id))`
- **Stratified 3-Block Design & Between-Subject Randomization:**
  - `V = 120` biopsy-proven master cases partitioned into 3 balanced blocks (`block_id in {0, 1, 2}`) of `K = 40` cases matched on malignancy prevalence, FST stratum, acral status, and modality.
  - `POST /api/study/start` runs stratified block randomization on `clinician_tier` (`PCP`, `RESIDENT`, `DERMATOLOGIST`), permanently locking one `assigned_arm` and one balanced `block_id` across all 40 cases for MRMC / crossed random-effects GLMM analysis.
- **`ARM2_FRONTIER_VLM` Cache Spec (`scripts/precompute_study_cache.py`):**
  - Backed offline by `gemini-2.5-pro` default (`--vlm-provider gemini|openai` supporting `gpt-4o`, plus `--mock-vlm` strictly for CI tests) with a standardized zero-shot clinical prompt returning `top_diagnosis`, `confidence_pct` (`0..100`), `biopsy_recommended: bool`, and `rationale` prose (no conformal abstention, no RAG).
- **State Machine:**
  - `GET /api/study/next_case`: Serves image(s) + metadata only; logs `case_opened_at = UTC_NOW()`.
  - `POST /api/study/submit_initial`: Returns `409 Conflict` if already submitted. Commits `initial_json` immutably. If `assigned_arm == ARM1_UNAIDED`, auto-commits `final_submitted_at = initial_submitted_at` and `final_json = initial_json`, returning `{"auto_completed": true, "next_ready": true}`.
  - `GET /api/study/reveal_ai`: Returns `403 Forbidden` if `initial_submitted_at IS NULL` or `assigned_arm == ARM1_UNAIDED`. Serves pre-cached JSON from `data/study_cache/<case_id>/<assigned_arm>.json`.
  - `POST /api/study/submit_final`: Commits `final_json` and unlocks the next `seq_idx`.

---

## 5. Phased Execution Tickets for `agy cli`

Execute strictly in order. Do not start the next ticket until every exit-gate test passes.

- **Ticket 1 — Clean Rebuild, `.venv312` & Canonical Schemas (Local M4 Pro):**
  - Archive v1 under `legacy-v1-archive`, purge legacy files, relocate `medsam_vit_b.pth` to `data/weights/`, write `backend/core/schemas.py`, minimal `backend/main.py` (`/health`), and `backend/tests/test_schemas.py`.
  - Exit Gate: `.venv312/bin/pytest backend/tests/test_schemas.py` passes (3-way `anatomical_domain`, `is_acral` rejected, zero-image rejected, `fst_clinician` isolated from `milk_tone_inverted`, modality-separated conformal strata, `ARM1_UNAIDED` auto-complete contract, `/api/simulate` returns 404).
- **Ticket 2 — Tier-A Data Fetcher & Leakage-Proof Master Index (Local M4 Pro):**
  - Write `scripts/download_public_data.py` (Tier A fetchers + Tier B plug-in hooks; `DERM7PT_USER`/`DERM7PT_PASS` or local zip fallback) and `scripts/build_master_index.py` (vignette-cropped within-modality dedup, explicit-patient-ID split guard, `<= 20` synthetic guard, 20-fold `StratifiedGroupKFold`, Tier B LODO exclusion from `train`, DermFM-Zero overlap filter).
  - Exit Gate: `pytest backend/tests/test_master_index.py` confirms zero cross-split `patient_uid` or within-modality near-duplicate overlap, zero explicit `patient_uid` collisions, zero unbiopsied rows in `cal`/`test`, zero Tier B rows in `train`, and zero `milk_tone_inverted` values in `fst_clinician`.
- **Ticket 3 — Backbones, 6-Token Dual-View Fusion, Guarded ROI QC & Concepts (M4 Pro Dev -> Colab Pro Train):**
  - Clone `third_party/DermFM-Zero`, build `backend/models/backbone_adapter.py` (canonical square resize for batched NaViT, `HF_TOKEN` auth), `backend/models/dual_stream.py` (masked mean-pooling, `logits_11class` masking + consistency loss), `backend/models/qc_artifact_gate.py` (soft shortcut warnings, MedSAM-only empty-mask guard), `backend/models/concept_head.py` (derm-only + OOF Platt 500-bootstrap CIs), and `scripts/train_multiview.py`.
  - Exit Gate: `pytest backend/tests/test_models_smoke.py` verifies sequential loading of `dermfm_zero` + `dermlip_panderm`, empty MedSAM mask -> `RETAKE_REQUIRED`, blurred-margin BALD image passes ROI blur, and clinical-only input -> `NONE_CLINICAL_ONLY`.
- **Ticket 4 — Modality-Separated Conformal & Whitened FAISS Retrieval (Local M4 Pro):**
  - Implement `backend/services/conformal_referral.py`, `scripts/calibrate_conformal.py`, `backend/services/phenotype_retrieval.py` (`faiss.omp_set_num_threads(1)`, `idx == -1` stripping, `fst_filter_applied` transparency), and `scripts/build_evidence_bank.py`.
  - Exit Gate: `pytest backend/tests/test_conformal_and_retrieval.py` verifies finite-sample quantile clamping without shrinkage, modality-separated strata, and macOS FAISS + PyTorch coexistence.
- **Ticket 5 — Normalized Evidence-Locked RAG & Refactored APIs (Local M4 Pro):**
  - Implement `backend/services/rag_scribe.py` (chunk-number allowlist + year/version stripping + exact excerpt lock), `backend/api/analyze.py`, `backend/api/scribe.py`, and `backend/core/dependencies.py`.
  - Exit Gate: `pytest backend/tests/test_rag_and_api.py` confirms `"71.2%"`, `"2019"`, `"1.0 cm"` (from chunk), and `"v2.2025"` pass verification while ungrounded numbers trigger `used_deterministic_fallback == True`.
- **Ticket 6 — Between-Subject Human-First Study Backend & React UI (Local M4 Pro):**
  - Implement `backend/services/study_store.py`, `backend/api/study.py`, `scripts/precompute_study_cache.py`, `scripts/run_paper_benchmarks.py`, `frontend/src/views/WorkbenchView.tsx`, `frontend/src/views/ReaderStudyView.tsx`, and `frontend/src/components/`.
  - Exit Gate: `pytest backend/tests/test_study_flow.py` confirms `reveal_ai` before `submit_initial` returns `403`, duplicate `submit_initial` returns `409`, `ARM1_UNAIDED` auto-commits `final_json = initial_json`, and every case in a participant's 40-case block keeps the same `assigned_arm`.

---

## 6. Kickoff Commands for `agy cli`

```bash
# 1. Verify MPS on Python 3.12 (.venv312)
.venv312/bin/python -c "import torch, faiss, pydantic, fastapi; print('MPS:', torch.backends.mps.is_available(), 'Torch:', torch.__version__, 'Pydantic:', pydantic.__version__)"

# 2. Run Ticket 1 schema & health suite
.venv312/bin/pytest backend/tests/test_schemas.py -v

# 3. Proceed to Ticket 2 only after Ticket 1 exits 0
```
