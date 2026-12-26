# Reporting Checklists: TRIPOD+AI, STARD-AI & TRIPOD-LLM

Complete mapping of [manuscript.md](manuscript.md) and [manuscript.tex](manuscript.tex) against **TRIPOD+AI** (Collins et al., *BMJ* 385, e078378, 2024; doi:10.1136/bmj-2023-078378; 27 items), **STARD-AI** (Sounderajah et al., *Nature Medicine* 31(10), 3283–3289, 2025; doi:10.1038/s41591-025-03953-8), and **TRIPOD-LLM** (Gallifant et al., *Nature Medicine* 31(1), 60–69, 2025; doi:10.1038/s41591-024-03425-5).

---

## Part A — TRIPOD+AI Checklist (27 Items)

| Item | Domain / Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| 1 | Title identifies conformal shift adaptation & VLM scaling audit in dermatology triage | Title | Complete |
| 2 | Concise Abstract (≤ 150 words) with Tier-A/B transfer, melanoma dilution, shift-audit & VLM scaling limits | Abstract | Complete |
| 3a | Background & clinical rationale (dark-skin shift, melanoma dilution, selective labeling, VLM ties) | Introduction | Complete |
| 3b | Intended clinical role, setting & specialist vs. primary-care prevalence scope | Introduction; Results (§2.2); Discussion | Complete |
| 3c | Objectives & computational safety-audit scope | Introduction; Fig. 1 | Complete |
| 4 | Open science: public repository DOIs, code availability & CC BY-NC-ND 4.0 licensing | Declarations | Complete |
| 5a | Data sources & study design (7 biopsy-grounded cohorts, strict external Tier-B isolation) | Results (§2.1); Methods (§4.1); Ext. Data Table 1 | Complete |
| 5b | Peer-reviewed dataset references & archive citations | References | Complete |
| 6 | Eligibility criteria (biopsy-proven cal/test, 17 test + 16 external cal out-of-scope exclusions) | Results (§2.1); Methods (§4.1) | Complete |
| 7 | Data preparation, vignette cropping, DDI/DDI-2 III–IV mapping, overlap filter & patient dedup | Results (§2.1); Methods (§4.1); Ext. Data Table 1 | Complete |
| 8a | Outcome definition (MILK10k binary malignancy + DDI/DDI-2 native endpoint disclosure & AK sensitivity analysis) | Results (§2.1); Methods (§4.1) | Complete |
| 8b | Blinding / skin-tone firewall excluding clinician FST from classifier inputs | Results (§2.1); Methods (§4.1); Fig. 1 | Complete |
| 9a | Predictor definitions & 6-token multimodal fusion inputs | Methods (§4.2); Fig. 1 | Complete |
| 9b | Handling of missing views & metadata (attention padding mask & Simpson's paradox ablation) | Results (§2.3); Methods (§4.2); Fig. 3d | Complete |
| 9c | Image pre-processing & canonical resizing | Methods (§4.2, §4.5) | Complete |
| 10 | Sample size & subgroup counts (`N = 2,238`, Tier-A/B, FST I–III/IV–VI, Acral, VLM-500 overlap) | Results (§2.1, §2.4); Ext. Data Table 1 | Complete |
| 11 | Model architecture, rank-16 LoRA hyperparameters, matched 749-row temp. scaling & OOF ensemble selection | Results (§2.2); Methods (§4.2) | Complete |
| 12 | Mondrian conformal calibration, melanoma floor, WCP $p_\infty$ diagnostics, selective-label ACI & 8-variant ablation | Results (§2.2–2.3); Methods (§4.3–4.4); Table 2 | Complete |
| 13 | Class imbalance & rare-histology dilution handling (label-conditional quantiles & melanoma floor) | Results (§2.2); Methods (§4.3) | Complete |
| 14 | Internal vs. zero-shot external vs. WCP vs. IPW/Vovk-DR ACI vs. static site calibration | Results (§2.2–2.3); Tables 1–2 | Complete |
| 15 | Metrics: AUROC, AUPRC, slope, CITL, O:E, Brier, ECE, ESS, $p_\infty$, $q_1=1$ freezes, referral burden, DCA | Tables 1–3; Figs. 2–3; Suppl. Table 1; Methods | Complete |
| 16 | Subgroup equity reporting (FST I–III vs. IV–VI, acral, per-dataset, Tier-A/B) | Tables 1–3; Results | Complete |
| 17 | Uncertainty quantification (1,000-resample patient-cluster bootstrap, paired DeLong, Holm–Bonferroni) | Tables 1–3; Methods (§4.5) | Complete |
| 18 | Sensitivity analyses (AK endpoint harmonization, $C$-regularization sweep, missing-token masking, exact Vovk $S_{(k)}$) | Results (§2.1–2.3); Table 2b; Fig. 3d | Complete |
| 19 | Participant & lesion flow accounting (`11,325 → 11,320 → 2,238` test; `2,261` external Tier-B) | Results (§2.1); Ext. Data Table 1 | Complete |
| 20a | Overall, internal/external & subgroup diagnostic performance verbatim | Results (§2.2–2.4); Tables 1–3 | Complete |
| 20b | Calibration reliability curves, slope, CITL, O:E, Brier & ECE | Results (§2.2); Table 1; Suppl. Table 1; Fig. 2d | Complete |
| 21 | Prevalence-adjusted DCA (2% primary care vs. 5%–20% specialist, spectrum-invariance assumption explicit) | Results (§2.2); Discussion; Fig. 2d | Complete |
| 22 | Native-bfloat16 3B–32B VLM scaling benchmark (`N = 500`), verbalized-tie collapse & dual-view ablation (`n = 139`) | Results (§2.4); Table 3; Fig. 4 | Complete |
| 23 | Full failure-mode transparency (melanoma specificity cost, WCP clamping, ACI freezes & ethical audit barrier) | Results (§2.2–2.3); Discussion | Complete |
| 24 | Prospective expertise-stratified clinician reader study identified as mandatory next step | Discussion | Complete |
| 25 | Interpretation of $p_\infty$ deployment-refusal diagnostics, $\alpha_0$ inertia, VLM saturation & Simpson's paradox | Results (§2.3–2.4); Discussion | Complete |
| 26 | Limitations (retrospective biopsy bias, DDI/DDI-2 straddling FST bins, closed VLM pretraining overlap, 4B/7B dual-view cap) | Discussion | Complete |
| 27 | Clinical translation & regulatory (FDA PCCP) implications for safe dermatology triage | Discussion | Complete |

---

## Part B — STARD-AI Key Diagnostic Accuracy Domains (Sounderajah et al., 2025)

| Domain | Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| Study design | Multi-archive retrospective diagnostic accuracy, conformal shift & VLM scaling audit | Abstract; Results; Methods; Fig. 1 | Complete |
| Index tests | DermFM-Zero, DermLIP-PanDerm, DINOv2, Equal-Logit (primary), Val. Stack, Qwen2.5-VL-3B/7B/32B, MedGemma-4B/27B, Gemini 3.5 Flash/Lite | Tables 1–3; Methods | Complete |
| Reference standard | Histopathologic biopsy malignancy labels (100% of test & VLM-500; MRA-MIDAS strictly `midas_path`; DDI/DDI-2 native + AK sensitivity) | Results (§2.1); Methods (§4.1); Ext. Data Table 1 | Complete |
| Leakage controls | 20-fold patient-grouped Tier-A splits, 100% Tier-B exclusion from training, 401-stem overlap filter, matched 749-row temp. scaling | Results (§2.1–2.2); Methods (§4.1–4.2) | Complete |
| Uncertainty & indeterminate | Mondrian abstention, melanoma floor, WCP clamping, ACI $q_1=1$ freezes, 5-fold out-of-fold split conformal | Tables 1–3; Methods (§4.3–4.5) | Complete |
| Prevalence & spectrum | Bayes-adjusted DCA across 2%–50.1% with explicit biopsy-spectrum invariance caveat | Results (§2.2); Discussion; Fig. 2d | Complete |
| Reproducibility | Full architecture/optimizer/LoRA specs, conformal/ACI equations, exact VLM prompts/tokens & fixed seeds | Methods (§4.1–4.5); Declarations | Complete |

---

## Part C — TRIPOD-LLM Reporting Items (Gallifant et al., 2025)

| Item | Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| Model identities & precision | `Qwen2.5-VL-3B/7B/32B-Instruct`, `MedGemma-4B/27B-IT` (strict native 16-bit bfloat16, 0 quantization); `Gemini 3.5 Flash/Flash-Lite` | Results (§2.4); Table 3; Methods (§4.5) | Complete |
| Prompts & inputs | Verbatim forced Yes/No log-odds prompt, structured JSON schema, Gemini 3.5 API parameters & verbatim prompts, matched metadata, single-view dermoscopy-first rule | Methods (§4.5); Suppl. Table 3 | Complete |
| Continuous vs. verbalized scores | Exact first-token log-odds (`Yes`/`No` 6-variant logsumexp, Qwen-32B residual mass bound) vs. verbalized JSON tie collapse | Results (§2.4); Table 3; Fig. 4b; Methods (§4.5) | Complete |
| Dual-view ablation & scaling | Controlled 139-case dual-view paired ablation (4B/7B) and logit-saturation vs. Simpson's paradox diagnostics (3B–32B) | Results (§2.4); Fig. 4d | Complete |
| Pretraining overlap & hardware | Explicit disclosure of closed-corpus VLM contamination bounds and Apple MPS vs. CUDA bfloat16 hardware split | Discussion; Methods (§4.5) | Complete |
