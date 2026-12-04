from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Modality(str, Enum):
    DERMOSCOPIC = "dermoscopic"
    CLINICAL = "clinical"
    PAIRED = "paired"


class Sex(str, Enum):
    MALE = "male"
    FEMALE = "female"
    UNKNOWN = "unknown"


class AnatomicalSite(str, Enum):
    PALM = "palm"
    SOLE = "sole"
    SUBUNGUAL = "subungual"
    MUCOSAL = "mucosal"
    TORSO = "torso"
    HEAD_NECK = "head_neck"
    UPPER_EXTREMITY = "upper_extremity"
    LOWER_EXTREMITY = "lower_extremity"
    ANOGENITAL_CUTANEOUS = "anogenital_cutaneous"
    OTHER_CUTANEOUS = "other_cutaneous"


class AnatomicalDomain(str, Enum):
    ACRAL_GLABROUS = "ACRAL_GLABROUS"
    OUT_OF_SCOPE_NAIL_MUCOSAL = "OUT_OF_SCOPE_NAIL_MUCOSAL"
    NON_ACRAL_CUTANEOUS = "NON_ACRAL_CUTANEOUS"


class FSTStratum(str, Enum):
    FST_I_III = "FST_I_III"
    FST_IV_VI = "FST_IV_VI"
    UNKNOWN_FST = "UNKNOWN_FST"


class BackboneId(str, Enum):
    DERMFM_ZERO = "dermfm_zero"
    DERMLIP_PANDERM = "dermlip_panderm"
    DINOV2_VITB14 = "dinov2_vitb14"


class QCStatus(str, Enum):
    PASS = "PASS"
    SHORTCUT_ARTIFACT_WARNING = "SHORTCUT_ARTIFACT_WARNING"
    RETAKE_REQUIRED = "RETAKE_REQUIRED"


class ChecklistUsed(str, Enum):
    DERM7PT = "DERM7PT"
    BRAAFF = "BRAAFF"
    NONE_CLINICAL_ONLY = "NONE_CLINICAL_ONLY"
    NONE_OUT_OF_SCOPE = "NONE_OUT_OF_SCOPE"


class TriageAction(str, Enum):
    LOW_RISK_MONITOR = "LOW_RISK_MONITOR"
    HIGH_RISK_BIOPSY_RECOMMENDED = "HIGH_RISK_BIOPSY_RECOMMENDED"
    CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL = "CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL"
    OUT_OF_SCOPE_SPECIALIST_REFERRAL = "OUT_OF_SCOPE_SPECIALIST_REFERRAL"
    RETAKE_REQUIRED = "RETAKE_REQUIRED"


class RetrievalSupportStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    INSUFFICIENT_MATCHING_REFERENCE = "INSUFFICIENT_MATCHING_REFERENCE"


class DX11Class(str, Enum):
    BCC = "bcc"
    NV = "nv"
    BKL = "bkl"
    SCCKA = "sccka"
    MEL = "mel"
    AKIEC = "akiec"
    DF = "df"
    INF = "inf"
    VASC = "vasc"
    BEN_OTH = "ben_oth"
    MAL_OTH = "mal_oth"


class StudyArm(str, Enum):
    ARM1_UNAIDED = "ARM1_UNAIDED"
    ARM2_FRONTIER_VLM = "ARM2_FRONTIER_VLM"
    ARM3_CONFORMAL_ONLY = "ARM3_CONFORMAL_ONLY"
    ARM4_FULL_SYSTEM = "ARM4_FULL_SYSTEM"


class ClinicianTier(str, Enum):
    PCP = "PCP"
    RESIDENT = "RESIDENT"
    DERMATOLOGIST = "DERMATOLOGIST"


MALIGNANT_11_CLASSES: frozenset[DX11Class] = frozenset(
    {
        DX11Class.MEL,
        DX11Class.BCC,
        DX11Class.SCCKA,
        DX11Class.AKIEC,
        DX11Class.MAL_OTH,
    }
)

TIER_B_LODO_DATASETS: frozenset[str] = frozenset({"mra_midas", "ddi", "ddi2"})

_ACRAL_SITES: frozenset[AnatomicalSite] = frozenset(
    {AnatomicalSite.PALM, AnatomicalSite.SOLE}
)
_OOS_SITES: frozenset[AnatomicalSite] = frozenset(
    {AnatomicalSite.SUBUNGUAL, AnatomicalSite.MUCOSAL}
)


def derive_anatomical_domain(site: AnatomicalSite) -> AnatomicalDomain:
    """Deterministic 3-way anatomical routing derived strictly from anatomical_site."""
    if site in _ACRAL_SITES:
        return AnatomicalDomain.ACRAL_GLABROUS
    if site in _OOS_SITES:
        return AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL
    return AnatomicalDomain.NON_ACRAL_CUTANEOUS


def derive_fst_stratum(fst_clinician: Optional[int]) -> FSTStratum:
    """Map clinician-graded Fitzpatrick (1..6) to equity stratum; never uses MILK10k tone."""
    if fst_clinician is None:
        return FSTStratum.UNKNOWN_FST
    if 1 <= fst_clinician <= 3:
        return FSTStratum.FST_I_III
    if 4 <= fst_clinician <= 6:
        return FSTStratum.FST_IV_VI
    raise ValueError(f"Invalid clinician FST value: {fst_clinician}")


def build_conformal_stratum_key(
    modality: Modality,
    anatomical_domain: AnatomicalDomain,
    fst_stratum: FSTStratum,
    fst_stratified_dermoscopy_enabled: bool = False,
) -> str:
    """Build modality-separated conformal stratum key without pooling PAIRED & DERMOSCOPIC."""
    if anatomical_domain == AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL:
        raise ValueError("Out-of-scope nail/mucosal lesions must not enter conformal calibration.")

    if anatomical_domain == AnatomicalDomain.ACRAL_GLABROUS:
        return f"{modality.value.upper()}|ACRAL_GLABROUS"

    if modality == Modality.CLINICAL or fst_stratified_dermoscopy_enabled:
        return f"{modality.value.upper()}|{fst_stratum.value}_NON_ACRAL"

    return f"{modality.value.upper()}|NON_ACRAL_CUTANEOUS"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PatientMetadata(StrictModel):
    age: Optional[float] = Field(default=None, ge=0.0, le=120.0)
    sex: Sex = Sex.UNKNOWN
    anatomical_site: AnatomicalSite
    anatomical_domain: Optional[AnatomicalDomain] = None
    fst_clinician: Optional[int] = Field(default=None, ge=1, le=6)
    milk_tone_inverted: Optional[int] = Field(default=None, ge=0, le=5)
    fst_stratum: Optional[FSTStratum] = None

    @model_validator(mode="after")
    def _validate_derived_fields(self) -> PatientMetadata:
        expected_domain = derive_anatomical_domain(self.anatomical_site)
        if self.anatomical_domain is None:
            self.anatomical_domain = expected_domain
        elif self.anatomical_domain != expected_domain:
            raise ValueError(
                f"anatomical_domain {self.anatomical_domain.value} does not match "
                f"anatomical_site {self.anatomical_site.value} ({expected_domain.value})."
            )

        expected_fst = derive_fst_stratum(self.fst_clinician)
        if self.fst_stratum is None:
            self.fst_stratum = expected_fst
        elif self.fst_stratum != expected_fst:
            raise ValueError(
                f"fst_stratum {self.fst_stratum.value} does not match "
                f"fst_clinician {self.fst_clinician} ({expected_fst.value})."
            )
        return self


class AnalyzeRequest(StrictModel):
    derm_image_base64: Optional[str] = None
    clin_image_base64: Optional[str] = None
    modality: Optional[Modality] = None
    backbone_id: BackboneId = BackboneId.DERMFM_ZERO
    metadata: PatientMetadata

    @model_validator(mode="after")
    def _validate_images_and_modality(self) -> AnalyzeRequest:
        has_derm = bool(self.derm_image_base64 and self.derm_image_base64.strip())
        has_clin = bool(self.clin_image_base64 and self.clin_image_base64.strip())
        if not has_derm and not has_clin:
            raise ValueError("At least one of derm_image_base64 or clin_image_base64 must be non-empty.")

        if has_derm and has_clin:
            derived = Modality.PAIRED
        elif has_derm:
            derived = Modality.DERMOSCOPIC
        else:
            derived = Modality.CLINICAL

        if self.modality is None:
            self.modality = derived
        elif self.modality != derived:
            raise ValueError(
                f"Explicit modality {self.modality.value} contradicts supplied images ({derived.value})."
            )
        return self


class QCGateResult(StrictModel):
    status: QCStatus
    mask_area_ratio: float = Field(ge=0.0, le=1.0)
    sigma_roi_sq: Optional[float] = Field(default=None, ge=0.0)
    q_art: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    ruler_head_trained: bool = False
    flagged_artifacts: list[str] = Field(default_factory=list)
    mask_overlay_base64: Optional[str] = None


class ConceptPrediction(StrictModel):
    name: str
    probability: float = Field(ge=0.0, le=1.0)
    ci_low: float = Field(ge=0.0, le=1.0)
    ci_high: float = Field(ge=0.0, le=1.0)
    weight: Optional[float] = None

    @model_validator(mode="after")
    def _validate_ci_bounds(self) -> ConceptPrediction:
        if not (self.ci_low <= self.probability <= self.ci_high):
            raise ValueError("Concept probability must lie within [ci_low, ci_high].")
        return self


class ConceptChecklistResult(StrictModel):
    checklist_used: ChecklistUsed
    concepts: list[ConceptPrediction] = Field(default_factory=list)
    braaff_expected_score: Optional[float] = None


class ConformalResult(StrictModel):
    stratum_key: str
    prediction_set: list[Literal["benign", "malignant"]]
    triage_action: TriageAction
    q_hat_malignant: float = Field(ge=0.0, le=1.0)
    q_hat_benign: float = Field(ge=0.0, le=1.0)
    alpha_fn: float = Field(gt=0.0, lt=1.0)
    alpha_fp: float = Field(gt=0.0, lt=1.0)
    n_cal_malignant: int = Field(ge=0)
    n_cal_benign: int = Field(ge=0)
    small_sample_clamped: bool = False


class PhenotypeNeighbor(StrictModel):
    lesion_uid: str
    source_dataset: str
    modality: Modality
    anatomical_domain: AnatomicalDomain
    fst_clinician: Optional[int] = Field(default=None, ge=1, le=6)
    dx_label: str
    biopsy_proven: Literal[True] = True
    similarity: float = Field(ge=-1.0, le=1.0)


class RetrievalResult(StrictModel):
    support_status: RetrievalSupportStatus
    fst_filter_applied: bool
    cutoff_used: float
    neighbors: list[PhenotypeNeighbor] = Field(default_factory=list)


class AnalyzeResponse(StrictModel):
    backbone_id: BackboneId
    modality: Modality
    anatomical_site: AnatomicalSite
    anatomical_domain: AnatomicalDomain
    fst_stratum: FSTStratum
    p_mal: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    predicted_11class: Optional[DX11Class] = None
    class_11_probs: Optional[dict[DX11Class, float]] = None
    qc: QCGateResult
    concepts: ConceptChecklistResult
    conformal: Optional[ConformalResult] = None
    retrieval: RetrievalResult
    triage_action: TriageAction

    @model_validator(mode="after")
    def _validate_clinical_and_oos_guards(self) -> AnalyzeResponse:
        expected_domain = derive_anatomical_domain(self.anatomical_site)
        if self.anatomical_domain != expected_domain:
            raise ValueError(
                f"anatomical_domain {self.anatomical_domain.value} does not match "
                f"anatomical_site {self.anatomical_site.value}."
            )

        if self.anatomical_domain == AnatomicalDomain.OUT_OF_SCOPE_NAIL_MUCOSAL:
            if self.triage_action != TriageAction.OUT_OF_SCOPE_SPECIALIST_REFERRAL:
                raise ValueError(
                    "Out-of-scope nail/mucosal sites must return OUT_OF_SCOPE_SPECIALIST_REFERRAL."
                )
            if self.concepts.checklist_used != ChecklistUsed.NONE_OUT_OF_SCOPE:
                raise ValueError("Out-of-scope sites must use NONE_OUT_OF_SCOPE checklist.")
            if self.concepts.concepts:
                raise ValueError("Out-of-scope sites must not emit dermoscopic concept predictions.")
            if self.conformal is not None or self.p_mal is not None:
                raise ValueError("Out-of-scope sites must not emit conformal or malignancy predictions.")
            return self

        if self.modality == Modality.CLINICAL:
            if self.concepts.checklist_used != ChecklistUsed.NONE_CLINICAL_ONLY:
                raise ValueError(
                    "CLINICAL modality must short-circuit to NONE_CLINICAL_ONLY concept checklist."
                )
            if self.concepts.concepts:
                raise ValueError("CLINICAL modality must not emit dermoscopic concepts.")

        return self


class GuidelineCitation(StrictModel):
    chunk_id: str
    source_document: str
    page_label: Optional[str] = None
    verbatim_excerpt: str


class ScribeReport(StrictModel):
    summary: str = Field(min_length=20)
    evidence_summary_bullets: list[str] = Field(min_length=1)
    citations: list[GuidelineCitation] = Field(default_factory=list)
    verified_substring_lock: bool
    used_deterministic_fallback: bool


class ScribeRequest(StrictModel):
    analysis: AnalyzeResponse


class MasterIndexRow(StrictModel):
    lesion_uid: str
    patient_uid: str
    has_explicit_patient_id: bool
    source_dataset: str
    modality: Modality
    derm_image_path: Optional[str] = None
    clin_image_path: Optional[str] = None
    age: Optional[float] = Field(default=None, ge=0.0, le=120.0)
    sex: Sex = Sex.UNKNOWN
    anatomical_site: AnatomicalSite
    anatomical_domain: Optional[AnatomicalDomain] = None
    fst_clinician: Optional[int] = Field(default=None, ge=1, le=6)
    milk_tone_inverted: Optional[int] = Field(default=None, ge=0, le=5)
    biopsy_proven: bool
    malignancy_binary: Literal[0, 1]
    dx_11class: Optional[DX11Class] = None
    monet_json: Optional[str] = None
    derm7pt_json: Optional[str] = None
    braaff_json: Optional[str] = None
    has_ruler_label: bool = False
    split: Literal["train", "val", "cal", "test", "unbiopsied_aux"]

    @model_validator(mode="after")
    def _validate_dataset_split_and_modality(self) -> MasterIndexRow:
        expected_domain = derive_anatomical_domain(self.anatomical_site)
        if self.anatomical_domain is None:
            self.anatomical_domain = expected_domain
        elif self.anatomical_domain != expected_domain:
            raise ValueError("anatomical_domain mismatch on MasterIndexRow.")

        if self.modality in {Modality.DERMOSCOPIC, Modality.PAIRED} and not self.derm_image_path:
            raise ValueError("derm_image_path is required for dermoscopic/paired rows.")
        if self.modality in {Modality.CLINICAL, Modality.PAIRED} and not self.clin_image_path:
            raise ValueError("clin_image_path is required for clinical/paired rows.")

        if self.split in {"cal", "test"} and not self.biopsy_proven:
            raise ValueError(
                f"Unbiopsied lesion cannot enter split='{self.split}'; use 'unbiopsied_aux'."
            )

        if self.source_dataset.lower() in TIER_B_LODO_DATASETS and self.split == "train":
            raise ValueError(
                f"Tier B LODO external dataset '{self.source_dataset}' must never enter split='train'."
            )
        return self


class StudyStartRequest(StrictModel):
    participant_code: str = Field(min_length=2, max_length=64)
    clinician_tier: ClinicianTier
    years_experience: int = Field(ge=0, le=70)
    uses_dermoscopy: bool


class StudyStartResponse(StrictModel):
    session_id: str
    participant_code: str
    clinician_tier: ClinicianTier
    assigned_arm: StudyArm
    block_id: int = Field(ge=0, le=2)
    total_cases: int = Field(ge=1)


class ClinicianAssessment(StrictModel):
    malignancy_suspicion_pct: float = Field(ge=0.0, le=100.0)
    biopsy_recommended: bool
    top_differential: str = Field(min_length=1, max_length=128)
    confidence_rating: int = Field(ge=1, le=5)
    notes: Optional[str] = Field(default=None, max_length=1000)


class SubmitInitialRequest(StrictModel):
    session_id: str
    case_id: str
    assessment: ClinicianAssessment
    submitted_at: Optional[datetime] = None


class SubmitInitialResponse(StrictModel):
    session_id: str
    case_id: str
    assigned_arm: StudyArm
    auto_completed: bool
    next_ready: bool

    @model_validator(mode="after")
    def _validate_arm1_auto_complete(self) -> SubmitInitialResponse:
        if self.assigned_arm == StudyArm.ARM1_UNAIDED:
            if not (self.auto_completed and self.next_ready):
                raise ValueError(
                    "ARM1_UNAIDED submit_initial must set auto_completed=True and next_ready=True."
                )
        else:
            if self.auto_completed or self.next_ready:
                raise ValueError(
                    "AI-assisted arms must remain locked until reveal_ai and submit_final."
                )
        return self


class Arm2FrontierVLMPayload(StrictModel):
    provider: Literal["gemini", "openai", "mock"]
    model_name: str
    top_diagnosis: str
    confidence_pct: float = Field(ge=0.0, le=100.0)
    biopsy_recommended: bool
    rationale: str = Field(min_length=10)


class SubmitFinalRequest(StrictModel):
    session_id: str
    case_id: str
    assessment: ClinicianAssessment


class SubmitFinalResponse(StrictModel):
    session_id: str
    case_id: str
    next_seq_idx: Optional[int] = None
    study_completed: bool = False
