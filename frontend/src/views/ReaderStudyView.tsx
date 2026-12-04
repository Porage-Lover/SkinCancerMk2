import { useState } from 'react';
import { ConceptChart } from '../components/ConceptChart.tsx';
import { ConformalBanner } from '../components/ConformalBanner.tsx';
import { EvidenceCards } from '../components/EvidenceCards.tsx';
import { QCBadge } from '../components/QCBadge.tsx';
import type {
  AnalyzeResponse,
  Arm2FrontierVLMPayload,
  ClinicianAssessment,
  ClinicianTier,
  ConformalResult,
  RevealAIResponse,
  StudyNextCaseResponse,
  StudyStartResponse,
  SubmitFinalResponse,
  SubmitInitialResponse,
} from '../types/api.ts';

const API_BASE = 'http://localhost:8000';

const DEFAULT_ASSESSMENT: ClinicianAssessment = {
  malignancy_suspicion_pct: 50,
  biopsy_recommended: false,
  top_differential: '',
  confidence_rating: 3,
  notes: '',
};

function isArm2Payload(val: unknown): val is Arm2FrontierVLMPayload {
  return typeof val === 'object' && val !== null && 'top_diagnosis' in val;
}

function isArm4Payload(val: unknown): val is AnalyzeResponse {
  return typeof val === 'object' && val !== null && 'qc' in val && 'retrieval' in val;
}

export function ReaderStudyView() {
  const [participantCode, setParticipantCode] = useState('');
  const [clinicianTier, setClinicianTier] = useState<ClinicianTier>('DERMATOLOGIST');
  const [yearsExperience, setYearsExperience] = useState('5');
  const [usesDermoscopy, setUsesDermoscopy] = useState(true);

  const [session, setSession] = useState<StudyStartResponse | null>(null);
  const [currentCase, setCurrentCase] = useState<StudyNextCaseResponse | null>(null);
  const [revealedAI, setRevealedAI] = useState<RevealAIResponse | null>(null);
  const [assessment, setAssessment] = useState<ClinicianAssessment>(DEFAULT_ASSESSMENT);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadNextCase = async (sessionId: string) => {
    const res = await fetch(`${API_BASE}/api/study/next_case?session_id=${encodeURIComponent(sessionId)}`);
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `Failed to load case (${res.status})`);
    }
    const nextData: StudyNextCaseResponse = await res.json();
    setCurrentCase(nextData);
    setRevealedAI(null);
    setAssessment({ ...DEFAULT_ASSESSMENT });

    if (
      !nextData.study_completed &&
      nextData.phase === 'FINAL' &&
      nextData.case_id &&
      nextData.assigned_arm !== 'ARM1_UNAIDED'
    ) {
      const revRes = await fetch(
        `${API_BASE}/api/study/reveal_ai?session_id=${encodeURIComponent(sessionId)}&case_id=${encodeURIComponent(nextData.case_id)}`
      );
      if (revRes.ok) {
        setRevealedAI(await revRes.json());
      }
    }
  };

  const handleEnroll = async () => {
    if (!participantCode.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/api/study/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          participant_code: participantCode.trim(),
          clinician_tier: clinicianTier,
          years_experience: Number(yearsExperience) || 0,
          uses_dermoscopy: usesDermoscopy,
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Enrollment failed (${res.status})`);
      }
      const startData: StudyStartResponse = await res.json();
      setSession(startData);
      await loadNextCase(startData.session_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to start study session.');
    } finally {
      setBusy(false);
    }
  };

  const handleSubmitInitial = async () => {
    if (!session || !currentCase?.case_id || !assessment.top_differential.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/api/study/submit_initial`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: session.session_id,
          case_id: currentCase.case_id,
          assessment: {
            ...assessment,
            top_differential: assessment.top_differential.trim(),
            notes: assessment.notes?.trim() || null,
          },
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Initial submit failed (${res.status})`);
      }
      const subData: SubmitInitialResponse = await res.json();
      if (subData.auto_completed && subData.next_ready) {
        // ARM1_UNAIDED 1-click advance
        await loadNextCase(session.session_id);
      } else {
        const revRes = await fetch(
          `${API_BASE}/api/study/reveal_ai?session_id=${encodeURIComponent(session.session_id)}&case_id=${encodeURIComponent(currentCase.case_id)}`
        );
        if (!revRes.ok) {
          throw new Error(`AI reveal failed (${revRes.status})`);
        }
        setRevealedAI(await revRes.json());
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to submit initial assessment.');
    } finally {
      setBusy(false);
    }
  };

  const handleSubmitFinal = async () => {
    if (!session || !currentCase?.case_id || !assessment.top_differential.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/api/study/submit_final`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: session.session_id,
          case_id: currentCase.case_id,
          assessment: {
            ...assessment,
            top_differential: assessment.top_differential.trim(),
            notes: assessment.notes?.trim() || null,
          },
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Final submit failed (${res.status})`);
      }
      const finData: SubmitFinalResponse = await res.json();
      if (finData.study_completed) {
        setCurrentCase({
          session_id: session.session_id,
          assigned_arm: session.assigned_arm,
          study_completed: true,
          total_cases: session.total_cases,
        });
        setRevealedAI(null);
      } else {
        await loadNextCase(session.session_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to submit final assessment.');
    } finally {
      setBusy(false);
    }
  };

  if (!session) {
    return (
      <section className="mx-auto max-w-lg rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <h2 className="text-lg font-semibold text-slate-900">
          Human-First Between-Subject Reader Study
        </h2>
        <p className="mt-1 text-xs text-slate-600">
          Participants are randomized into a single study arm across a balanced 40-case block.
          Initial clinical judgment is logged immutably before any AI output is revealed.
        </p>

        {error && (
          <p className="mt-3 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
            {error}
          </p>
        )}

        <div className="mt-4 space-y-3 text-xs">
          <div>
            <label htmlFor="rs-code" className="block font-medium text-slate-700">
              Participant Code
            </label>
            <input
              id="rs-code"
              type="text"
              placeholder="e.g. CLIN_014"
              value={participantCode}
              onChange={(e) => setParticipantCode(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-slate-900"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label htmlFor="rs-tier" className="block font-medium text-slate-700">
                Clinician Tier
              </label>
              <select
                id="rs-tier"
                value={clinicianTier}
                onChange={(e) => setClinicianTier(e.target.value as ClinicianTier)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-slate-900"
              >
                <option value="PCP">Primary Care (PCP)</option>
                <option value="RESIDENT">Dermatology Resident</option>
                <option value="DERMATOLOGIST">Board-Certified Dermatologist</option>
              </select>
            </div>
            <div>
              <label htmlFor="rs-years" className="block font-medium text-slate-700">
                Years Experience
              </label>
              <input
                id="rs-years"
                type="number"
                min={0}
                max={70}
                value={yearsExperience}
                onChange={(e) => setYearsExperience(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-slate-900"
              />
            </div>
          </div>

          <label className="flex items-center gap-2 pt-1 text-slate-700">
            <input
              type="checkbox"
              checked={usesDermoscopy}
              onChange={(e) => setUsesDermoscopy(e.target.checked)}
            />
            Routinely uses dermoscopy in clinical practice
          </label>

          <button
            type="button"
            disabled={busy || participantCode.trim().length < 2}
            onClick={handleEnroll}
            className="mt-2 w-full rounded-lg bg-slate-900 px-4 py-2.5 font-semibold text-white hover:bg-slate-800 disabled:bg-slate-300"
          >
            {busy ? 'Starting Session…' : 'Begin Blinded Reading Block'}
          </button>
        </div>
      </section>
    );
  }

  if (currentCase?.study_completed) {
    return (
      <section className="mx-auto max-w-lg rounded-xl border border-emerald-200 bg-white p-6 text-center shadow-xs">
        <span className="inline-block rounded-full bg-emerald-100 px-3 py-1 text-xs font-semibold text-emerald-800">
          Block Complete
        </span>
        <h2 className="mt-3 text-lg font-semibold text-slate-900">
          Thank you, {session.participant_code}
        </h2>
        <p className="mt-1.5 text-xs text-slate-600">
          All {session.total_cases} cases in Block {session.block_id + 1} ({session.assigned_arm})
          have been recorded immutably in the study audit log.
        </p>
      </section>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs shadow-xs">
        <div>
          <span className="font-semibold text-slate-900">{session.participant_code}</span> ·{' '}
          <span className="text-slate-600">{session.clinician_tier}</span> ·{' '}
          <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-slate-800">
            {session.assigned_arm}
          </span>
        </div>
        <div className="font-semibold text-slate-700">
          Case {(currentCase?.seq_idx ?? 0) + 1} of {currentCase?.total_cases ?? session.total_cases}
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-xs text-rose-900">
          {error}
        </div>
      )}

      {currentCase && (
        <div className="grid gap-6 lg:grid-cols-2">
          {/* Case Imagery & Metadata */}
          <section className="space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
            <h3 className="text-sm font-semibold text-slate-900">
              Case {currentCase.case_id} ({currentCase.modality})
            </h3>
            <div className="flex flex-wrap gap-2 text-xs text-slate-600">
              <span className="rounded bg-slate-100 px-2 py-0.5">
                Site: {currentCase.anatomical_site}
              </span>
              <span className="rounded bg-slate-100 px-2 py-0.5">
                Age: {currentCase.age ?? 'Unknown'}
              </span>
              <span className="rounded bg-slate-100 px-2 py-0.5">Sex: {currentCase.sex}</span>
              <span className="rounded bg-slate-100 px-2 py-0.5">
                FST: {currentCase.fst_stratum}
              </span>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              {currentCase.derm_image_base64 && (
                <div>
                  <p className="mb-1 text-[11px] font-medium text-slate-500">Dermoscopic</p>
                  <img
                    src={currentCase.derm_image_base64}
                    alt="Study dermoscopic lesion"
                    className="max-h-64 w-full rounded-lg border border-slate-200 bg-slate-950/5 object-contain"
                  />
                </div>
              )}
              {currentCase.clin_image_base64 && (
                <div>
                  <p className="mb-1 text-[11px] font-medium text-slate-500">Clinical Close-Up</p>
                  <img
                    src={currentCase.clin_image_base64}
                    alt="Study clinical lesion"
                    className="max-h-64 w-full rounded-lg border border-slate-200 bg-slate-950/5 object-contain"
                  />
                </div>
              )}
            </div>
          </section>

          {/* Right Panel: Human-First Form + Conditional AI Reveal */}
          <div className="space-y-4">
            {revealedAI && (
              <section className="space-y-3 rounded-xl border border-slate-300 bg-slate-50 p-4 shadow-xs">
                <h3 className="text-sm font-semibold text-slate-900">
                  Stage 2 AI Support ({revealedAI.assigned_arm})
                </h3>
                {isArm2Payload(revealedAI.ai_payload) ? (
                  <div className="rounded-lg border border-slate-200 bg-white p-4 text-xs">
                    <div className="flex items-center justify-between">
                      <strong className="text-sm text-slate-900">
                        {revealedAI.ai_payload.top_diagnosis}
                      </strong>
                      <span className="font-semibold text-slate-700">
                        {revealedAI.ai_payload.confidence_pct.toFixed(0)}% confidence
                      </span>
                    </div>
                    <p className="mt-1 font-medium text-slate-800">
                      Biopsy Recommended:{' '}
                      {revealedAI.ai_payload.biopsy_recommended ? 'Yes' : 'No'}
                    </p>
                    <p className="mt-2 text-slate-600">{revealedAI.ai_payload.rationale}</p>
                  </div>
                ) : isArm4Payload(revealedAI.ai_payload) ? (
                  <div className="space-y-3">
                    <ConformalBanner
                      triageAction={revealedAI.ai_payload.triage_action}
                      pMal={revealedAI.ai_payload.p_mal}
                      conformal={revealedAI.ai_payload.conformal}
                    />
                    <QCBadge qc={revealedAI.ai_payload.qc} />
                    <ConceptChart concepts={revealedAI.ai_payload.concepts} />
                    <EvidenceCards retrieval={revealedAI.ai_payload.retrieval} />
                  </div>
                ) : (
                  <ConformalBanner
                    triageAction={(revealedAI.ai_payload as ConformalResult).triage_action}
                    pMal={null}
                    conformal={revealedAI.ai_payload as ConformalResult}
                  />
                )}
              </section>
            )}

            <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
              <h3 className="text-sm font-semibold text-slate-900">
                {revealedAI
                  ? 'Stage 2 — Final Post-AI Assessment'
                  : 'Stage 1 — Blinded Unaided Assessment'}
              </h3>

              <div className="mt-3 space-y-3 text-xs">
                <div>
                  <label htmlFor="rs-suspicion" className="block font-medium text-slate-700">
                    Malignancy Suspicion: {assessment.malignancy_suspicion_pct}%
                  </label>
                  <input
                    id="rs-suspicion"
                    type="range"
                    min={0}
                    max={100}
                    value={assessment.malignancy_suspicion_pct}
                    onChange={(e) =>
                      setAssessment((prev) => ({
                        ...prev,
                        malignancy_suspicion_pct: Number(e.target.value),
                      }))
                    }
                    className="mt-1 w-full"
                  />
                </div>

                <div>
                  <label htmlFor="rs-diff" className="block font-medium text-slate-700">
                    Top Differential Diagnosis
                  </label>
                  <input
                    id="rs-diff"
                    type="text"
                    placeholder="e.g. Melanoma, BCC, Nevus"
                    value={assessment.top_differential}
                    onChange={(e) =>
                      setAssessment((prev) => ({ ...prev, top_differential: e.target.value }))
                    }
                    className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-slate-900"
                  />
                </div>

                <div className="flex items-center justify-between gap-4">
                  <label className="flex items-center gap-2 font-medium text-slate-700">
                    <input
                      type="checkbox"
                      checked={assessment.biopsy_recommended}
                      onChange={(e) =>
                        setAssessment((prev) => ({
                          ...prev,
                          biopsy_recommended: e.target.checked,
                        }))
                      }
                    />
                    Recommend Biopsy / Excision
                  </label>

                  <div className="flex items-center gap-2">
                    <label htmlFor="rs-conf" className="font-medium text-slate-700">
                      Confidence (1–5)
                    </label>
                    <select
                      id="rs-conf"
                      value={assessment.confidence_rating}
                      onChange={(e) =>
                        setAssessment((prev) => ({
                          ...prev,
                          confidence_rating: Number(e.target.value),
                        }))
                      }
                      className="rounded-md border border-slate-300 bg-white px-2 py-1 text-slate-900"
                    >
                      {[1, 2, 3, 4, 5].map((n) => (
                        <option key={n} value={n}>
                          {n}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <button
                  type="button"
                  disabled={busy || !assessment.top_differential.trim()}
                  onClick={revealedAI ? handleSubmitFinal : handleSubmitInitial}
                  className="w-full rounded-lg bg-slate-900 px-4 py-2.5 font-semibold text-white hover:bg-slate-800 disabled:bg-slate-300"
                >
                  {busy
                    ? 'Saving…'
                    : revealedAI
                      ? 'Submit Final Assessment & Next Case'
                      : session.assigned_arm === 'ARM1_UNAIDED'
                        ? 'Submit Unaided Assessment & Next Case'
                        : 'Lock Initial Assessment & Reveal AI'}
                </button>
              </div>
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
