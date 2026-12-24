# Reporting Checklists: TRIPOD+AI, STARD-AI & TRIPOD-LLM

Complete mapping of [manuscript.md](file:///Users/user36/Documents/Projects/SkinCancerMk2/paper/manuscript.md) and [manuscript.tex](file:///Users/user36/Documents/Projects/SkinCancerMk2/paper/manuscript.tex) against **TRIPOD+AI** (Collins et al., *BMJ* 2024; 27 items), **STARD-AI** (Sounderajah et al., *Nature Medicine* 31(10), 3283–3289, 2025; doi:10.1038/s41591-025-03953-8), and **TRIPOD-LLM** (Gallifant et al., *Nature Medicine* 2025). Every item is complete with zero placeholders.

---

## Part A — TRIPOD+AI Checklist (27 Items)

| Item | Domain / Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| 1 | Title identifies conformal shift adaptation, multi-vendor audit & target cohorts | Title | Complete |
| 2 | Concise Abstract with exact ACI feedback regimes, MedGemma/Qwen VLM-500 & RAG | Abstract | Complete |
| 3a | Background & clinical rationale (dark skin, selective labeling, VLM ties) | Introduction | Complete |
| 3b | Intended clinical role, setting & specialist vs. primary-care scope | Introduction; Discussion | Complete |
| 3c | Objectives & safety-audit scope | Introduction; Results | Complete |
| 4 | Open science: data DOIs, code availability & CC BY-NC-ND 4.0 compliance | Declarations | Complete |
| 5a | Data sources & study design (7 public cohorts, strict external validation) | Results (s1); Methods; Ext. Data Table 1 | Complete |
| 5b | Archive citations & peer-reviewed dataset references (Tschandl et al., 2026) | Declarations; References | Complete |
| 6 | Eligibility criteria (biopsy-proven cal/test, OOS exclusion) | Results (s1); Methods | Complete |
| 7 | Data preparation, vignette cropping, DDI III–IV mapping & dedup | Methods; Ext. Data Table 1 | Complete |
| 8a | Outcome definition (binary histopathology malignancy) | Methods; Ext. Data Table 1 | Complete |
| 8b | Blinding / skin-tone schema firewall | Results (s1); Methods; Fig. 1 | Complete |
| 9a | Predictor definitions & tabular inputs (FST excluded) | Methods; Fig. 1 | Complete |
| 9b | Handling of missing predictors (padding mask & missingness flag) | Results (s6); Methods; Fig. 4c | Complete |
| 9c | Image pre-processing, canonical resizing & 8-view TTA | Methods | Complete |
| 10 | Sample size & subgroup counts (`N=2,238`, `FST IV–VI`, `Acral`, `VLM-500`) | Results (s1, s5); Ext. Data Table 1 | Complete |
| 11 | Model architecture, LoRA, MixStyle clinical specialist & stacking (`val n=749`) | Results (s2); Methods | Complete |
| 12 | Tuning, WCP, Naive/IPW-Audit/Oracle Online ACI & low-shot adaptation | Results (s3); Methods; Table 1b | Complete |
| 13 | Class imbalance handling (focal loss, label-conditional conformal) | Methods | Complete |
| 14 | Zero-shot LODO vs. WCP vs. IPW-ACI vs. 50% site-calibrated conformal | Results (s2–s3); Table 1a–b | Complete |
| 15 | Metrics: AUROC, AUPRC, slope, CITL, O:E, Brier, ECE, ESS, DCA | Tables 1–2; Figs. 2–3; Methods | Complete |
| 16 | Subgroup equity reporting (FST IV–VI, acral, per-dataset, modality) | Tables 1–2; Results | Complete |
| 17 | Uncertainty quantification (1,000-resample cluster bootstrap & DeLong) | Tables 1–2; Methods | Complete |
| 18 | Sensitivity analyses (ACI feedback/delay, missing tokens, exact Vovk, val-QC) | Results (s3, s6); Fig. 4 | Complete |
| 19 | Participant flow & exact accounting (`11,325 → 2,238`; `880 → 877 → 749`) | Results (s1, s6); Ext. Data Table 1 | Complete |
| 20a | Overall & subgroup diagnostic performance verbatim | Results (s2–s5); Tables 1–2 | Complete |
| 20b | Calibration curves, slope, CITL, O:E, Brier, ECE (no Hosmer-Lemeshow) | Results (s2); Table 1a; Fig. 2d | Complete |
| 21 | Ensemble-aligned DCA (specialist 10%–50% vs. primary-care 2% & Bayes) | Results (s4); Discussion; Fig. 2d | Complete |
| 22 | Multi-vendor medical VLM-500 (`MedGemma-4B-IT`, `Qwen2.5-VL-7B/3B`, `Gemini`) | Results (s5); Table 2; Fig. 3 | Complete |
| 23 | Module audits (MedSAM feedback, quarantined MONET, checklists, FAISS, RAG) | Results (s6–s7); Fig. 4 | Complete |
| 24 | Prospective clinician validation scope boundary as future work | Discussion (Limitations) | Complete |
| 25 | Interpretation of selective labeling, ESS collapse & acral CV+ `k=n=20` tail | Results (s5); Discussion | Complete |
| 26 | Limitations (retrospective bias, DDI III–IV, benign PDF gap, licensing) | Discussion | Complete |
| 27 | Clinical deployment requirements (IPW audits, token logits, site data) | Discussion | Complete |

---

## Part B — STARD-AI Key Diagnostic Accuracy Domains (Sounderajah et al., 2025)

| Domain | Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| Study design | Multi-cohort retrospective diagnostic accuracy & shift-adaptation audit | Abstract; Results (s1–s3); Methods | Complete |
| Index tests | DermFM-Zero, DermLIP-PanDerm, DINOv2, ensemble, specialist, MedGemma-4B-IT, Qwen2.5-VL-7B/3B, Gemini 3.5 Flash/Lite | Tables 1–2; Methods | Complete |
| Reference standard | Histopathologic biopsy malignancy labels (100% of primary test & VLM-500) | Results (s1, s5); Ext. Data Table 1 | Complete |
| Data leakage controls | Patient-grouped splits, dedup, overlap filter, canonical pipeline, `val n=749` stacking | Results (s1–s2, s5–s6); Methods | Complete |
| Quality control & failures | Non-blocking MedSAM feedback (`869+8=877` val) & MONET dermoscopy quarantine | Results (s6); Fig. 4a | Complete |
| Uncertainty & indeterminate | WCP/IPW-ACI/Mondrian/CV+ abstention & insufficient-reference retrieval rates | Tables 1–2; Results (s3, s5–s6) | Complete |
| Prevalence distortion | Ensemble-aligned specialist (10%–50%) vs. primary-care (2%) & Bayes DCA | Results (s4); Discussion; Fig. 2d | Complete |
| Reproducibility | Exact splits, seed=42, BFGS MLE, paired DeLong & archived JSON | Methods; Declarations | Complete |

---

## Part C — TRIPOD-LLM Reporting Items (VLM & Local LLM Audits)

| Item | Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| Model identities & versions | `MedGemma-4B-IT`, `Qwen2.5-VL-7B-Instruct`, `Qwen2.5-VL-3B-Instruct`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `llama3.1` (8B) | Results (s5, s7); Table 2; Methods | Complete |
| Continuous vs. verbalized scores | Exact token log-odds (`500`/`498` distinct) vs. verbalized integer ties (`8`/`10` unique) | Results (s5); Table 2; Fig. 3a–b | Complete |
| Symmetric conformal VLM | Identical 5-fold CV+ across `N=500`, `FST IV–VI (218)`, `Acral (113)` & nested `120` | Results (s5); Table 2; Fig. 3 | Complete |
| Retrieval relevance & safety | Unfiltered vs. category-routed `Q→G` (`0.0%` bleed) & benign surveillance (`0.0%` surgical prose) | Results (s7); Fig. 4c | Complete |
| Hallucination & grounding audit | Live 120-case Llama 3.1 audit: schema, numeric & verbatim substring failure | Results (s7); Fig. 4c | Complete |
| Failure-mode mitigation | Benign-excluded, category-routed deterministic extractive guideline injection | Results (s7); Discussion | Complete |
