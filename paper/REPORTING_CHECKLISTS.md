# Reporting Checklists: TRIPOD+AI, STARD-AI & TRIPOD-LLM

Complete mapping of [manuscript.md](manuscript.md), [manuscript.tex](manuscript.tex), and [supplementary.tex](supplementary.tex) against the official 27-item **TRIPOD+AI** statement (Collins et al., *BMJ* 385, e078378, 2024; doi:10.1136/bmj-2023-078378), **STARD-AI** (Sounderajah et al., *Nature Medicine* 31(10), 3283–3289, 2025; doi:10.1038/s41591-025-03953-8), and **TRIPOD-LLM** (Gallifant et al., *Nature Medicine* 31(1), 60–69, 2025; doi:10.1038/s41591-024-03425-5).

---

## Part A — Official TRIPOD+AI Checklist (Collins et al., BMJ 2024; 27 Items)

| Item | Official Domain / Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| 1 | Title identifies conformal shift adaptation & VLM scaling audit in dermatology triage | Title | Complete |
| 2 | Structured Abstract (≤ 150 words) with Tier-A/B transfer, melanoma dilution, shift-audit & VLM scaling limits | Abstract | Complete |
| 3a–b | Background, clinical rationale & intended clinical context (specialist vs. primary-care prevalence) | Introduction; Results (§2.2); Discussion | Complete |
| 4 | Explicit study objectives across all three computational safety-audit pillars | Introduction; Fig. 1 | Complete |
| 5a–b | Data sources, study design & seven peer-reviewed biopsy-grounded archives | Results (§2.1); Methods (§4.1); Ext. Data Table 1 | Complete |
| 6a–c | Eligibility criteria, biopsy ground truth, out-of-scope nail/mucosal exclusions & setting | Results (§2.1); Methods (§4.1) | Complete |
| 7 | Data preparation, deduplication rules (with vignette cropping scoped strictly to dedup), overlap filter & FST map | Results (§2.1); Methods (§4.1); Suppl. Table 2 | Complete |
| 8a–c | Outcome harmonization (MRA-MIDAS lesion pathology, DDI/DDI-2 native + AK sensitivity) & FST input firewall | Results (§2.1); Methods (§4.1); Suppl. Table 2 | Complete |
| 9a–c | Predictor definitions (6-token multimodal inputs) & image preprocessing | Methods (§4.2); Fig. 1 | Complete |
| 10 | Sample sizes & subgroup counts (`N = 2,238`, `2,261`, `500`, FST I–III/IV–VI, Acral) | Results (§2.1, §2.4); Ext. Data Table 1 | Complete |
| 11 | Missing views & metadata handling (key-padding mask & Simpson's paradox ablation) | Results (§2.3); Methods (§4.2); Fig. 3d | Complete |
| 12a–g | LoRA architecture/loss/schedule, 749-val $T^*$, per-archive exact Vovk conformal, WCP/ACI & VLM protocol | Methods (§4.2–4.5); Tables 1–3 | Complete |
| 13 | Class imbalance & rare-histology melanoma dilution handling (label-conditional quantiles & melanoma floor) | Results (§2.2); Methods (§4.3); Fig. 2b | Complete |
| 14 | Fairness & equity evaluation (FST I–III vs. IV–VI, acral, skin-tone firewall) | Results (§2.1–2.4); Tables 1–3 | Complete |
| 15 | Model output specification (triage prediction sets, calibrated probabilities, VLM log-odds) | Methods (§4.3, §4.5); Fig. 1 | Complete |
| 16 | Internal vs. external evaluation differences & strict 0% Tier-B training isolation | Results (§2.1–2.3); Methods (§4.1, §4.4) | Complete |
| 17 | Ethical approval (secondary analysis of publicly available de-identified datasets; IRB exempt) | Declarations | Complete |
| 18a–f | Open science: funding, competing interests, protocol, registration, archive DOIs & code release | Declarations | Complete |
| 19 | Patient & public involvement (none; retrospective computational audit of public archives) | Declarations | Complete |
| 20a–c | Participant/lesion flow (`11,325 → 11,320 → 2,238` test; `2,261` external), FST & unbiopsied train/val counts | Results (§2.1); Ext. Data Table 1 | Complete |
| 21 | Model development details & parsimonious OOF equal-logit selection (`n = 749` & `746` checks) | Results (§2.2); Methods (§4.2); Suppl. Table 2 | Complete |
| 22 | Model specification (LoRA `qkv`/`proj`, equal-logit $T^* = 0.7413$, per-archive quantiles) | Methods (§4.2–4.4); Suppl. Table 3 | Complete |
| 23a–b | Overall, per-archive & subgroup discrimination, calibration (Brier/ECE), cluster-boot & DeLong Holm tests, DCA | Results (§2.2–2.4); Tables 1–3; Suppl. Tables 1–3 | Complete |
| 24 | Model updating under shift (static local curve, WCP $p_\infty$, streaming selective-label ACI, 8-var. ablation) | Results (§2.3); Methods (§4.4); Table 2; Fig. 3 | Complete |
| 25 | Interpretation of melanoma specificity cost, $p_\infty$ refusal diagnostics, $\alpha_0$ inertia & VLM tie collapse | Discussion | Complete |
| 26 | Limitations (retrospective bias, straddling FST bins, closed VLM pretraining, Apple MPS vs. CUDA, 4B/7B dual-view cap) | Discussion; Suppl. Table 3 | Complete |
| 27a–c | Clinical usability, FDA PCCP regulatory implications & mandatory prospective expertise-stratified clinician validation | Discussion | Complete |

---

## Part B — STARD-AI Key Diagnostic Accuracy Domains (Sounderajah et al., 2025)

| Domain | Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| Study design | Multi-archive retrospective diagnostic accuracy, conformal shift & VLM scaling audit | Abstract; Results; Methods; Fig. 1 | Complete |
| Index tests | DermFM-Zero, DermLIP-PanDerm, DINOv2, Equal-Logit (primary), Val. Stack, Qwen2.5-VL-3B/7B/32B, MedGemma-4B/27B, Gemini 3.5 Flash/Lite | Tables 1–3; Suppl. Tables 1, 3 | Complete |
| Reference standard | 100% histopathologic biopsy labels on held-out test & VLM-500 (MRA-MIDAS lesion pathology; DDI/DDI-2 native + AK sensitivity) | Results (§2.1); Methods (§4.1); Ext. Data Table 1 | Complete |
| Leakage controls | 20-fold patient-grouped Tier-A splits, 100% Tier-B exclusion from training, 401-stem overlap filter, matched 749-row temp. scaling | Results (§2.1–2.2); Methods (§4.1–4.2); Suppl. Table 2 | Complete |
| Uncertainty & indeterminate | Per-archive exact Vovk abstention, melanoma floor, WCP clamping, ACI $q_1=1$ freezes, 5-fold OOF split conformal | Tables 1–3; Methods (§4.3–4.5) | Complete |
| Prevalence & spectrum | Bayes-adjusted DCA across 2%–50.1% evaluated against max(Treat-All, Treat-None) with explicit spectrum-invariance caveat | Results (§2.2); Discussion; Fig. 2d | Complete |
| Reproducibility | Exact architecture/loss/LoRA/augmentation specs, conformal/ACI equations, verbatim VLM prompts/tokens & fixed seeds | Methods (§4.1–4.5); Declarations; Suppl. Table 3 | Complete |

---

## Part C — TRIPOD-LLM Reporting Items (Gallifant et al., 2025)

| Item | Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| Model identities & precision | `Qwen2.5-VL-3B/7B/32B-Instruct`, `MedGemma-4B/27B-IT` (strict native 16-bit bfloat16, 0 quantization); `Gemini 3.5 Flash/Flash-Lite` | Results (§2.4); Table 3; Suppl. Table 3 | Complete |
| Prompts & inputs | Verbatim forced Yes/No log-odds prompt, structured JSON schema, Gemini 3.5 API parameters & verbatim prompts, matched metadata, single-view dermoscopy-first rule | Methods (§4.5); Suppl. Table 3 | Complete |
| Continuous vs. verbalized scores | First-token log-odds (6-var. Qwen-3B/7B; 5-var. Qwen-32B & MedGemma-4B/27B with exact residual mass bounds + Brier/ECE) vs. verbalized JSON tie collapse | Results (§2.4); Table 3; Fig. 4b; Suppl. Table 3 | Complete |
| Modalities & scaling | Controlled 139-case 4B/7B dual-view ablation, single-view Equal-Logit VLM-500 sensitivity, and logit-saturation vs. Simpson's paradox diagnostics | Results (§2.4); Fig. 4d; Suppl. Table 3 | Complete |
| Pretraining overlap & hardware | Explicit disclosure of closed-corpus VLM contamination bounds and Apple MPS vs. CUDA bfloat16 hardware split | Discussion; Methods (§4.5); Suppl. Table 3 | Complete |
