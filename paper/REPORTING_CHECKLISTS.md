# Reporting Checklists: TRIPOD+AI, STARD-AI & TRIPOD-LLM

Complete mapping of [manuscript.md](file:///Users/user36/Documents/Projects/SkinCancerMk2/paper/manuscript.md) and [manuscript.tex](file:///Users/user36/Documents/Projects/SkinCancerMk2/paper/manuscript.tex) against **TRIPOD+AI** (Collins et al., *BMJ* 385, q902, 2024; 27 items), **STARD-AI** (Sounderajah et al., *Nature Medicine* 31(10), 3283–3289, 2025; doi:10.1038/s41591-025-03953-8), and **TRIPOD-LLM** (Gallifant et al., *Nature Medicine* 31, 60–69, 2025). Every item is complete with zero placeholders.

---

## Part A — TRIPOD+AI Checklist (27 Items)

| Item | Domain / Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| 1 | Title identifies conformal shift adaptation, multi-vendor scaling audit & foundation models | Title | Complete |
| 2 | Concise Abstract with Tier-A/B split, FST IV–VI limits, $p_\infty$-gated controller & 3B–32B VLM scaling | Abstract | Complete |
| 3a | Background & clinical rationale (dark skin, selective labeling, VLM ties) | Introduction | Complete |
| 3b | Intended clinical role, setting & specialist vs. primary-care scope | Introduction; Discussion | Complete |
| 3c | Objectives & safety-audit scope | Introduction; Results | Complete |
| 4 | Open science: data DOIs, code availability & CC BY-NC-ND 4.0 compliance | Declarations | Complete |
| 5a | Data sources & study design (7 public cohorts, strict external validation) | Results (§1); Methods; Ext. Data Table 1 | Complete |
| 5b | Archive citations & peer-reviewed dataset references (Tschandl et al., 2026) | Declarations; References | Complete |
| 6 | Eligibility criteria (biopsy-proven cal/test, 17 test + 16 Tier-B cal OOS exclusions) | Results (§1); Methods; Ext. Data Table 1 | Complete |
| 7 | Data preparation, vignette cropping, DDI III–IV mapping, MILK10k scale & dedup | Results (§1); Methods; Ext. Data Table 1 | Complete |
| 8a | Outcome definition (binary histopathology malignancy incl. AKIEC triage mapping) | Results (§1); Methods; Ext. Data Table 1 | Complete |
| 8b | Blinding / skin-tone schema firewall | Results (§1); Methods; Fig. 1 | Complete |
| 9a | Predictor definitions & tabular inputs (FST excluded) | Methods; Fig. 1 | Complete |
| 9b | Handling of missing predictors (padding mask & missingness flag) | Results (§6); Methods; Fig. 4c | Complete |
| 9c | Image pre-processing, canonical resizing & 8-view TTA | Methods | Complete |
| 10 | Sample size & subgroup counts (`N=2,238`, Tier-A/B, `FST I–III/IV–VI`, `Acral`, `VLM-500` overlap) | Results (§1, §5); Ext. Data Table 1 | Complete |
| 11 | Model architecture, LoRA, L2 stacking (`val n=749`) & negative clin.-view aug. ablation | Results (§2); Methods | Complete |
| 12 | Tuning, patient-grouped WCP, parameter-free $p_\infty$ gate, Vovk reservoir guard & 8-variant ablation | Results (§3); Methods; Table 2 | Complete |
| 13 | Class imbalance handling (focal loss, label-conditional conformal) | Methods | Complete |
| 14 | Internal vs. zero-shot external vs. WCP vs. IPW-ACI vs. $p_\infty$-gated vs. 50% site-cal | Results (§2–§3); Tables 1–2 | Complete |
| 15 | Metrics: AUROC, AUPRC, slope, CITL, O:E, Brier, ECE, ESS, $p_\infty$, $q_1=1$ freezes, DCA | Tables 1–3; Figs. 2–3; Methods | Complete |
| 16 | Subgroup equity reporting (FST I–III vs. IV–VI, acral, per-dataset, modality, Tier-A/B) | Tables 1–3; Results | Complete |
| 17 | Uncertainty quantification (1,000-resample cluster bootstrap & paired DeLong) | Tables 1–3; Methods | Complete |
| 18 | Sensitivity analyses (ACI feedback/delay, missing tokens, exact Vovk, val-QC) | Results (§3, §6); Fig. 4 | Complete |
| 19 | Participant flow & exact accounting (`11,325 → 2,238`; `880 → 877 → 749`; `2,261` Tier-B) | Results (§1, §6); Ext. Data Table 1 | Complete |
| 20a | Overall, Tier-A/B & subgroup diagnostic performance verbatim | Results (§2–§5); Tables 1–3 | Complete |
| 20b | Calibration curves, slope, CITL, O:E, Brier, ECE (no Hosmer-Lemeshow) | Results (§2); Table 1; Fig. 2d | Complete |
| 21 | Ensemble-aligned DCA (specialist 5%–50% vs. primary-care 2% & prior-shifted limits) | Results (§4); Discussion; Fig. 2d | Complete |
| 22 | Harmonized native-bf16 3B–32B VLM-500 (5 VLMs + Tier-A/B split, dual-view paired-139 & scaling diag.) | Results (§5); Table 3; Fig. 3 | Complete |
| 23 | Module audits & production quarantines (MedSAM API, MONET, FAISS $n_{\mathrm{mal}} \ge 20$, summed-family RAG) | Results (§6–§7); Fig. 4 | Complete |
| 24 | Prospective clinician validation scope boundary as future work | Discussion (Limitations) | Complete |
| 25 | Interpretation of Kish ESS paradox, Vovk non-degeneracy guard, $q_1=1$ freezes & acral tail | Results (§3, §5); Discussion | Complete |
| 26 | Limitations (retrospective bias, DDI III–IV, no >70B/GPT/Claude, discharge biopsy ethics, benign PDF gap) | Discussion | Complete |
| 27 | Clinical deployment requirements (ethical audit limits, token logits, site calibration) | Discussion | Complete |

---

## Part B — STARD-AI Key Diagnostic Accuracy Domains (Sounderajah et al., 2025)

| Domain | Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| Study design | Multi-cohort retrospective diagnostic accuracy & shift-adaptation audit | Abstract; Results (§1–§3); Methods | Complete |
| Index tests | DermFM-Zero, DermLIP-PanDerm, DINOv2, L2 stack, clin.-view spec., MedGemma-4B/27B-IT, Qwen2.5-VL-3B/7B/32B, Gemini 3.5 Flash/Lite | Tables 1–3; Methods | Complete |
| Reference standard | Histopathologic biopsy malignancy labels (100% of primary test & VLM-500; AKIEC mapped positive) | Results (§1, §5); Ext. Data Table 1 | Complete |
| Data leakage controls | Patient-grouped splits, patient-grouped WCP CV, dedup, overlap filter, `val n=749` stacking | Results (§1–§3, §5–§6); Methods | Complete |
| Quality control & failures | Non-blocking MedSAM feedback (`869+8=877` val) & MONET dermoscopy quarantine | Results (§6); Fig. 4a | Complete |
| Uncertainty & indeterminate | WCP/IPW-ACI/$p_\infty$-gated/Mondrian/5-fold abstention, $q_1=1$ freezes & retrieval support | Tables 1–3; Results (§3, §5–§6) | Complete |
| Prevalence distortion | Ensemble-aligned specialist (5%–50%) vs. primary-care (2%) & prior-shifted DCA caveats | Results (§4); Discussion; Fig. 2d | Complete |
| Reproducibility | Exact splits, seed=42, BFGS MLE, paired DeLong/bootstrap & archived JSON | Methods; Declarations | Complete |

---

## Part C — TRIPOD-LLM Reporting Items (VLM & Local LLM Audits)

| Item | Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| Model identities & versions | `MedGemma-4B/27B-IT`, `Qwen2.5-VL-3B/7B/32B-Instruct`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `llama3.1` (8B) | Results (§5, §7); Table 3; Methods | Complete |
| Continuous vs. verbalized scores | Harmonized native-bf16 exact token log-odds (`495–500` raw distinct) vs. verbalized ties (`5–10` unique) across `3B–32B` + dual-view paired-139 ablation | Results (§5); Table 3; Fig. 3a–b | Complete |
| Symmetric conformal VLM | Identical 5-fold cross-validated split conformal across `N=500`, `Tier-B (303)`, `FST IV–VI (218)`, `Acral (113)` & `Nested 120` | Results (§5); Table 3; Fig. 3 | Complete |
| Retrieval relevance & safety | Unfiltered vs. summed-family routed `Q→G` (`0.0%` bleed), `SCC/AKIEC` (`66.7%` Rec@4) & benign/diagnostic surgical filter | Results (§7); Fig. 4c | Complete |
| Hallucination & grounding audit | Synchronized live 120-case Llama 3.1 audit on routed chunks (`100.0%` schema, `97.5%` numeric, `18.33%` verbatim, `82.5%` interception) | Results (§7); Fig. 4c | Complete |
| Failure-mode mitigation | Benign-excluded, category-routed deterministic extractive guideline injection | Results (§7); Discussion | Complete |
