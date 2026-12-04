export type Modality = 'dermoscopic' | 'clinical' | 'paired';
export type Sex = 'male' | 'female' | 'unknown';
export type AnatomicalSite =
  | 'palm'
  | 'sole'
  | 'subungual'
  | 'mucosal'
  | 'torso'
  | 'head_neck'
  | 'upper_extremity'
  | 'lower_extremity'
  | 'anogenital_cutaneous'
  | 'other_cutaneous';

export type AnatomicalDomain =
  | 'ACRAL_GLABROUS'
  | 'OUT_OF_SCOPE_NAIL_MUCOSAL'
  | 'NON_ACRAL_CUTANEOUS';

export type FSTStratum = 'FST_I_III' | 'FST_IV_VI' | 'UNKNOWN_FST';

export type BackboneId = 'dermfm_zero' | 'dermlip_panderm' | 'dinov2_vitb14';

export type QCStatus = 'PASS' | 'SHORTCUT_ARTIFACT_WARNING' | 'RETAKE_REQUIRED';

export type ChecklistUsed =
  | 'DERM7PT'
  | 'BRAAFF'
  | 'NONE_CLINICAL_ONLY'
  | 'NONE_OUT_OF_SCOPE';

export type TriageAction =
  | 'LOW_RISK_MONITOR'
  | 'HIGH_RISK_BIOPSY_RECOMMENDED'
  | 'CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL'
  | 'OUT_OF_SCOPE_SPECIALIST_REFERRAL'
  | 'RETAKE_REQUIRED';

export type RetrievalSupportStatus = 'SUPPORTED' | 'INSUFFICIENT_MATCHING_REFERENCE';

export type DX11Class =
  | 'bcc'
  | 'nv'
  | 'bkl'
  | 'sccka'
  | 'mel'
  | 'akiec'
  | 'df'
  | 'inf'
  | 'vasc'
  | 'ben_oth'
  | 'mal_oth';

export type StudyArm =
  | 'ARM1_UNAIDED'
  | 'ARM2_FRONTIER_VLM'
  | 'ARM3_CONFORMAL_ONLY'
  | 'ARM4_FULL_SYSTEM';

export type ClinicianTier = 'PCP' | 'RESIDENT' | 'DERMATOLOGIST';

export interface QCGateResult {
  status: QCStatus;
  mask_area_ratio: number;
  sigma_roi_sq: number | null;
  q_art: number | null;
  ruler_head_trained: boolean;
  flagged_artifacts: string[];
  mask_overlay_base64: string | null;
}

export interface ConceptPrediction {
  name: string;
  probability: number;
  ci_low: number;
  ci_high: number;
  weight: number | null;
}

export interface ConceptChecklistResult {
  checklist_used: ChecklistUsed;
  concepts: ConceptPrediction[];
  braaff_expected_score: number | null;
}

export interface ConformalResult {
  stratum_key: string;
  prediction_set: Array<'benign' | 'malignant'>;
  triage_action: TriageAction;
  q_hat_malignant: number;
  q_hat_benign: number;
  alpha_fn: number;
  alpha_fp: number;
  n_cal_malignant: number;
  n_cal_benign: number;
  small_sample_clamped: boolean;
}

export interface PhenotypeNeighbor {
  lesion_uid: string;
  source_dataset: string;
  modality: Modality;
  anatomical_domain: AnatomicalDomain;
  fst_clinician: number | null;
  dx_label: string;
  biopsy_proven: true;
  similarity: number;
}

export interface RetrievalResult {
  support_status: RetrievalSupportStatus;
  fst_filter_applied: boolean;
  cutoff_used: number;
  neighbors: PhenotypeNeighbor[];
}

export interface AnalyzeResponse {
  backbone_id: BackboneId;
  modality: Modality;
  anatomical_site: AnatomicalSite;
  anatomical_domain: AnatomicalDomain;
  fst_stratum: FSTStratum;
  p_mal: number | null;
  predicted_11class: DX11Class | null;
  class_11_probs: Partial<Record<DX11Class, number>> | null;
  qc: QCGateResult;
  concepts: ConceptChecklistResult;
  conformal: ConformalResult | null;
  retrieval: RetrievalResult;
  triage_action: TriageAction;
}

export interface GuidelineCitation {
  chunk_id: string;
  source_document: string;
  page_label: string | null;
  verbatim_excerpt: string;
}

export interface ScribeReport {
  summary: string;
  evidence_summary_bullets: string[];
  citations: GuidelineCitation[];
  verified_substring_lock: boolean;
  used_deterministic_fallback: boolean;
}

export interface StudyStartResponse {
  session_id: string;
  participant_code: string;
  clinician_tier: ClinicianTier;
  assigned_arm: StudyArm;
  block_id: number;
  total_cases: number;
}

export interface StudyNextCaseResponse {
  session_id: string;
  assigned_arm: StudyArm;
  study_completed: boolean;
  total_cases: number;
  seq_idx?: number;
  case_id?: string;
  phase?: 'INITIAL' | 'FINAL';
  modality?: Modality;
  anatomical_site?: AnatomicalSite;
  age?: number | null;
  sex?: Sex;
  fst_stratum?: FSTStratum;
  derm_image_base64?: string | null;
  clin_image_base64?: string | null;
}

export interface ClinicianAssessment {
  malignancy_suspicion_pct: number;
  biopsy_recommended: boolean;
  top_differential: string;
  confidence_rating: number;
  notes?: string | null;
}

export interface SubmitInitialResponse {
  session_id: string;
  case_id: string;
  assigned_arm: StudyArm;
  auto_completed: boolean;
  next_ready: boolean;
}

export interface Arm2FrontierVLMPayload {
  provider: 'gemini' | 'openai' | 'mock';
  model_name: string;
  top_diagnosis: string;
  confidence_pct: number;
  biopsy_recommended: boolean;
  rationale: string;
}

export interface RevealAIResponse {
  session_id: string;
  case_id: string;
  assigned_arm: StudyArm;
  ai_payload: Arm2FrontierVLMPayload | ConformalResult | AnalyzeResponse;
}

export interface SubmitFinalResponse {
  session_id: string;
  case_id: string;
  next_seq_idx: number | null;
  study_completed: boolean;
}
