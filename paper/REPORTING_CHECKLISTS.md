# Official Item-by-Item Reporting Checklists: TRIPOD+AI, STARD-AI & TRIPOD-LLM

Complete item-by-item mapping of [manuscript.md](manuscript.md), [manuscript.tex](manuscript.tex), and [supplementary.tex](supplementary.tex) against **TRIPOD+AI** (Collins et al., *BMJ* 385, e078378, 2024; 27 items), **STARD-AI** (Sounderajah et al., *Nature Medicine* 31(10), 3283–3289, 2025; 30 items), and **TRIPOD-LLM** (Gallifant et al., *Nature Medicine* 31(1), 60–69, 2025; 19 items).

---

## Part A — Official TRIPOD+AI Checklist (Collins et al., BMJ 2024; 27 Items)

| Item | Official Guideline Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| 1 | Title identifies diagnostic triage, shift adaptation & VLM audit | Title | Complete |
| 2 | Summary Abstract (≤ 150 words; unstructured Nature Portfolio format) | Abstract | Complete |
| 3a–b | Background, clinical rationale & intended clinical context | Introduction; Results (§2.2); Discussion | Complete |
| 4 | Explicit study objectives across all three audit pillars | Introduction; Fig. 1 | Complete |
| 5a–b | Data sources, study design & seven peer-reviewed archives | Results (§2.1); Methods (§4.1); Ext. Data Table 1 | Complete |
| 6a–c | Eligibility, biopsy ground truth, OOS exclusions & setting | Results (§2.1); Methods (§4.1) | Complete |
| 7 | Data preparation, dedup rules, vignette scope, MILK10k tone & FST map | Results (§2.1); Methods (§4.1); Suppl. Table 2 | Complete |
| 8a–c | Outcome definition (MRA-MIDAS, AK check) & FST firewall | Results (§2.1); Methods (§4.1); Suppl. Table 2 | Complete |
| 9a–c | Predictors (6-token multimodal inputs) & preprocessing | Methods (§4.2); Fig. 1 | Complete |
| 10 | Sample sizes & subgroup counts (`N = 2,238`, `2,261`, `500`) | Results (§2.1, §2.4); Ext. Data Table 1 | Complete |
| 11 | Missing views/metadata handling (key-padding mask ablation) | Results (§2.3); Methods (§4.2); Fig. 3d | Complete |
| 12a–g | LoRA specs, focal/aux loss, 749-val $T^*$, per-archive Vovk, ACI, VLM | Methods (§4.2–4.5); Tables 1–3 | Complete |
| 13 | Class imbalance & melanoma histologic dilution (3 floor scopes) | Results (§2.2); Methods (§4.3); Suppl. Table 2 | Complete |
| 14 | Fairness/equity evaluation (FST I–III vs. IV–VI, acral, FST firewall) | Results (§2.1–2.4); Tables 1–3 | Complete |
| 15 | Model output specification (triage sets, probabilities, log-odds) | Methods (§4.3, §4.5); Fig. 1 | Complete |
| 16 | Internal vs. external evaluation differences & Tier-B isolation | Results (§2.1–2.3); Methods (§4.1, §4.4) | Complete |
| 17 | Ethical approval / de-identified public secondary-data exemption | Declarations | Complete |
| 18a–f | Open science: funding, COI, protocol, registration, data DOIs, code | Declarations | Complete |
| 19 | Patient & public involvement (none; retrospective public audit) | Declarations | Complete |
| 20a–c | Participant/lesion flow, demographics, histology & FST distribution | Results (§2.1–2.2); Ext. Data Table 1 | Complete |
| 21 | Model development details & OOF equal-logit selection | Results (§2.2); Methods (§4.2); Suppl. Table 2 | Complete |
| 22 | Model specification (LoRA targets, equal-logit $T^*$, quantiles) | Methods (§4.2–4.4); Suppl. Table 3 | Complete |
| 23a–b | Overall, per-archive & subgroup metrics, Brier/ECE, CIs, DCA | Results (§2.2–2.4); Tables 1–3; Suppl. Tables 1–3 | Complete |
| 24 | Model updating (WCP $p_\infty$ + low-dim. WCP, selective-label ACI, 8-var. ablation) | Results (§2.3); Methods (§4.4); Table 2; Suppl. Table 4; Fig. 3 | Complete |
| 25 | Interpretation of melanoma cost, shift collapse & VLM ties | Discussion | Complete |
| 26 | Limitations (retrospective bias, FST bins, overlap/backend bounds) | Discussion; Suppl. Table 3 | Complete |
| 27a–c | Clinical usability, FDA PCCP implications & prospective study need | Discussion | Complete |

---

## Part B — Official STARD-AI Checklist (Sounderajah et al., Nature Medicine 2025; 30 Items)

| Item | STARD-AI Reporting Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| 1 | Title identifies diagnostic accuracy & AI safety evaluation | Title | Complete |
| 2 | Summary abstract with key diagnostic metrics | Abstract | Complete |
| 3 | Scientific & clinical background, including intended AI role | Introduction; Discussion | Complete |
| 4 | Study objectives and pre-specified hypotheses (Holm families) | Introduction; Methods (§4.5) | Complete |
| 5 | Study design (retrospective multi-archive external validation) | Results (§2.1); Methods (§4.1); Fig. 1 | Complete |
| 6 | Eligibility criteria (biopsy-proven test, OOS nail/mucosal exclusions) | Results (§2.1); Methods (§4.1) | Complete |
| 7 | Data sources, settings & 7 peer-reviewed archive citations | Results (§2.1); Methods (§4.1); Ext. Data Table 1 | Complete |
| 8 | Data collection/harmonization rules & deduplication pipeline | Results (§2.1); Methods (§4.1) | Complete |
| 9 | Reference standard definition (histopathology; MRA-MIDAS & AK rules) | Results (§2.1); Methods (§4.1); Suppl. Table 2 | Complete |
| 10a–b | Index tests specified (3 LoRA encoders, ensembles, 7 VLMs) | Methods (§4.2, §4.5); Suppl. Table 3 | Complete |
| 11 | Rationale for reference standard & AK-harmonization sensitivity | Results (§2.1); Methods (§4.1); Suppl. Table 2 | Complete |
| 12a–b | Pre-specified positivity thresholds (conformal $\alpha_{\mathrm{fn}}=0.05$, $p_t$) | Methods (§4.3–4.5) | Complete |
| 13a–b | Blinding / leakage firewalls (0% Tier-B train, FST excluded) | Results (§2.1); Methods (§4.1); Fig. 1 | Complete |
| 14 | Statistical methods for accuracy, calibration, CIs & multiplicity | Methods (§4.3, §4.5) | Complete |
| 15 | Handling of indeterminate outputs (conformal abstention, freezes) | Results (§2.2–2.4); Methods (§4.3–4.5) | Complete |
| 16 | Handling of missing views/metadata (attention key-padding mask) | Results (§2.3); Methods (§4.2); Fig. 3d | Complete |
| 17 | Subgroup/fairness analyses (FST I–III vs. IV–VI, acral, per-site) | Tables 1–3; Suppl. Tables 1–2 | Complete |
| 18 | Sample size accounting & power limits (`n = 6` FST IV–VI mel.) | Results (§2.1–2.2); Discussion | Complete |
| 19 | Flow of lesions/patients (`11,325 → 11,320 → 2,238 / 2,261`) | Results (§2.1); Ext. Data Table 1 | Complete |
| 20 | Baseline characteristics, FST bins, modality & histology breakdown | Results (§2.1–2.2); Ext. Data Table 1 | Complete |
| 21a–b | Severity/histology spectrum & biopsy-enrichment prevalence caveats | Results (§2.2); Discussion | Complete |
| 22 | Retrospective archive provenance (no clinical delay) | Methods (§4.1); Ext. Data Table 1 | Complete |
| 23 | Cross-tabulated counts (FN, TN, abstention, missed-cancer histology) | Results (§2.2); Tables 1–3; Suppl. Tables 1–2 | Complete |
| 24 | Estimates of accuracy with 95% patient-cluster bootstrap CIs | Tables 1–3; Suppl. Tables 1, 3 | Complete |
| 25 | Adverse-event proxies (missed melanomas, referral burden, DCA harm) | Results (§2.2–2.3); Fig. 2b,d | Complete |
| 26 | Limitations, spectrum bias, overlap bounds & hardware asymmetries | Discussion; Methods (§4.5) | Complete |
| 27 | Implications for clinical triage, PCCP governance & future trials | Discussion | Complete |
| 28 | Registration / protocol availability (retrospective non-trial audit) | Declarations | Complete |
| 29 | Access to datasets (7 archive DOIs) and reproducibility code | Declarations | Complete |
| 30 | Sources of funding, ethics exemption & competing interests | Declarations | Complete |

---

## Part C — Official TRIPOD-LLM Checklist (Gallifant et al., Nature Medicine 2025; 19 Items)

| Item | TRIPOD-LLM Reporting Requirement | Location in Manuscript | Status |
| :--- | :--- | :--- | :---: |
| 1 | Title identifies vision-language scaling evaluation in triage | Title | Complete |
| 2 | Abstract reports VLM sample size, precision, AUROC & tie collapse | Abstract | Complete |
| 3 | Background & rationale for evaluating VLMs as triage aids | Introduction | Complete |
| 4 | Objectives (3B–32B scaling, log-odds vs. verbal, dual-view) | Introduction; Results (§2.4) | Complete |
| 5 | Data sources, nested pools (`N = 500`, Nested-120) & biopsy labels | Results (§2.4); Methods (§4.5) | Complete |
| 6 | Eligibility & subgroup retention (all 218 IV–VI + 113 acral) | Results (§2.4); Methods (§4.5) | Complete |
| 7 | Image resizing (768 px open; 1,024 px cloud) & view selection | Methods (§4.5); Suppl. Table 3 | Complete |
| 8 | Ground-truth outcome matching across VLM & encoder evaluations | Methods (§4.1, §4.5) | Complete |
| 9 | Verbatim system/user prompts, metadata fields & JSON schema | Methods (§4.5); Suppl. Table 3 | Complete |
| 10 | Model identifiers, parameter sizes, native bf16 precision & dates | Results (§2.4); Methods (§4.5); Suppl. Table 3 | Complete |
| 11 | Decoding parameters (greedy, 160-token cap; Flash 512 thinking) | Methods (§4.5); Suppl. Table 3 | Complete |
| 12 | Score extraction (first-token log-odds 5/6-var. bounds vs. verbal) | Results (§2.4); Methods (§4.5); Suppl. Table 3 | Complete |
| 13 | Conformal wrapper, 5-fold subgroup refit & multiplicity control | Results (§2.4); Methods (§4.5); Table 3 | Complete |
| 14 | Subgroup fairness (Tier-B 303, FST IV–VI 218, Acral 113) | Results (§2.4); Table 3; Fig. 4c | Complete |
| 15 | Compute hardware disclosure (CUDA vs. Apple MPS bf16) | Methods (§4.5); Discussion; Suppl. Table 3 | Complete |
| 16 | Ethics, funding, data DOIs & code archive availability | Declarations | Complete |
| 17 | Parse/native-JSON rates (2,500/2,500; 278/278), calibration & bounds | Results (§2.4); Table 3; Suppl. Table 3 | Complete |
| 18 | Failure analysis (tie collapse, saturation, Simpson's paradox, dual-view) | Results (§2.4); Fig. 4b,d | Complete |
| 19 | Limitations (closed pretraining overlap, 32B cap, no cloud logprobs) | Discussion | Complete |
