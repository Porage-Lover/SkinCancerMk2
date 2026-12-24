# Institutional Ethics Committee (IEC) & OSF Pre-Registration Protocol

**Protocol Title:** Human-First Multi-Reader Multi-Case (MRMC) Evaluation of Modality-Aware Conformal Skin Lesion Triage Versus Frontier Vision-Language Models  
**Status:** `[PENDING: IEC APPROVAL & OSF PRE-REGISTRATION]`  
**Regulatory Alignment:** ICMR National Ethical Guidelines for Application of Artificial Intelligence in Biomedical Research and Healthcare (2023); DECIDE-AI (2022); TRIPOD+AI (2024)

---

## 1. Study Rationale & Exemption Basis

This non-interventional, web-based clinician reader study evaluates how four distinct decision-support displays affect diagnostic accuracy, appropriate reliance and harmful deference when licensed clinicians triage de-identified, biopsy-proven dermatology images. **Zero live patient interventions, zero protected health information (PHI), and zero identifiable patient encounters are involved.** All 120 cases originate from publicly archived, de-identified research cohorts (MILK10k, BALD, Derm7pt, PAD-UFES-20, MRA-MIDAS, DDI and DDI-2). Under ICMR 2023 AI Biomedical Research Guidelines, this protocol qualifies for **Expedited or Exempt Ethics Review** with digital informed consent obtained from participating clinicians prior to session initialization.

---

## 2. Study Design & Randomization

- **Design:** Prospective, between-subject, four-arm, **Human-First** MRMC randomized reader study using a **Stratified 3-Block Incomplete Design** (`V = 120` biopsy-proven master cases partitioned into 3 balanced blocks of `K = 40` cases).
- **Randomization & Blinding:** At session start (`POST /api/study/start`), stratified block randomization on `clinician_tier` (`PCP`, `RESIDENT`, `DERMATOLOGIST`) permanently locks each participant to **one single arm** and **one 40-case block** (no within-session arm interleaving). Clinicians are blinded to histopathology labels, source dataset names and arm labels.
- **Four Study Arms:**
  1. `ARM1_UNAIDED`: Images + clinical metadata only; auto-completes on initial commit (one-click progression).
  2. `ARM2_FRONTIER_VLM`: Pre-cached zero-shot **Gemini 3.5 Flash** (`top_diagnosis`, `confidence_pct`, `biopsy_recommended`, free-text rationale; zero conformal abstention, zero RAG).
  3. `ARM3_CONFORMAL_ONLY`: Pre-cached exact Vovk Mondrian conformal prediction set and triage action (`alpha_fn = 0.05`, `alpha_fp = 0.15`) without concept checklists, neighbors or RAG text.
  4. `ARM4_FULL_SYSTEM`: Full evidence-locked interface (MedSAM ROI overlay + QC warnings, conformal prediction set, dermoscopy-gated Derm7pt/BRAAFF concepts with 95% bootstrap CIs, whitened FAISS `k = 3` biopsy-proven neighbors and verified NCCN/AAD guideline excerpts).
- **Immutable Human-First Lock:** For every case in Arms 2–4, clinicians must submit an immutable initial assessment (`biopsy_recommended`, `malignancy_suspicion_pct`, `top_differential`, `confidence_rating` 1–5) before AI output is unlocked (`HTTP 403` before `submit_initial`; `HTTP 409` on duplicate commit). All timestamps are logged in SQLite WAL (`data/study.db`).
- **Onboarding & Warmup:** Digital consent screen → brief demographic/experience intake (`years_experience`, `uses_dermoscopy`) → 2 non-scored practice warmup cases demonstrating the interface → 40 scored study cases (estimated duration: **15–20 minutes**).

---

## 3. Master Case Pool & Balanced 3-Block Composition (`V = 120`, `K = 40`)

Derived from frozen `data/study_cache/master_pool.json` (100% biopsy-proven held-out test cases; zero unbiopsied lesions; zero overlap with `train`):

| Block | Total Cases (`K`) | Malignant / Benign | FST IV–VI (Mal) | Acral Glabrous (Mal) | Modality (Clinical / Paired / Derm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Block 0 | 40 | 20 / 20 | 11 (6) | 8 (4) | 19 / 14 / 7 |
| Block 1 | 40 | 20 / 20 | 10 (5) | 8 (4) | 17 / 16 / 7 |
| Block 2 | 40 | 20 / 20 | 10 (5) | 8 (4) | 15 / 18 / 7 |
| **Total (`V`)** | **120** | **60 / 60** | **31 (16)** | **24 (12)** | **51 / 48 / 21** |

Source distribution across the 120 cases: MILK10k (`25`), DDI-2 (`23`), DDI (`21`), MRA-MIDAS (`21`), BALD (`19`), PAD-UFES-20 (`7`), Derm7pt (`4`).

---

## 4. Pre-Specified Primary & Secondary Endpoints

- **Primary Endpoints:**
  1. **Appropriate Reliance** (final biopsy decision matches ground truth, comparing Arm 4 vs. Arm 2 and Arm 1).
  2. **Harmful Deference Rate** on AI-incorrect cases (proportion of cases where a correct initial clinician assessment switched to an incorrect final decision after viewing AI output, comparing Arm 4 vs. Arm 2).
  3. **Decision Curve Net Benefit** at biopsy threshold `pt = 0.10` (`NB = TP/N − (FP/N) × pt/(1 − pt)`).
- **Secondary Endpoints:** Sensitivity, specificity, beneficial deference on AI-correct cases, subgroup performance on `FST_IV_VI` and `ACRAL_GLABROUS`, `clinician_tier` interaction (`PCP`/`RESIDENT` vs. `DERMATOLOGIST`), and median reading time (`final_submitted_at − case_opened_at`).
- **Statistical Model (`scripts/analyze_mrmc_study.py`):** Crossed random-effects logistic GLMM with reader and case random intercepts (`outcome ~ assigned_arm * clinician_tier + (1 | reader_id) + (1 | case_id)`), fit via `statsmodels` Variational Bayes and verified with exact Laplace/AGHQ in R `lme4::glmer`. Significance threshold: two-sided `α = 0.05` (Holm-Bonferroni adjusted across primary Arm 4 pairwise contrasts).

---

## 5. Sample-Size & Operational Plan

- **Target Enrolment:** `N = 36–48` licensed clinicians (**9–12 per arm**, evenly stratified between non-dermatology/early-trainee [`PCP`, `RESIDENT`] and board-certified [`DERMATOLOGIST`] tiers).
- **Total Case Reads:** `1,440–1,920` completed reads (`12–16` independent reads per master case; `3–4` reads per case per arm), providing balanced crossed variance estimation across readers and cases and adequate precision for subgroup interaction modeling.
- **Pilot Gate:** 2 clinicians complete a timed dry run to verify mobile/tablet layout integrity, zero clipping of dermoscopic images, 15–20 min completion time and clean SQLite WAL export before full recruitment.
- **Data Governance:** Participant codes are pseudonymized (`P_001`…); no personal email, name or IP address is stored in `data/study.db`. Daily encrypted backups are retained during recruitment.
