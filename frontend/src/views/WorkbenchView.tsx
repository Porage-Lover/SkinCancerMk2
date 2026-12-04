import { useState, type ChangeEvent } from 'react';
import { ConceptChart } from '../components/ConceptChart.tsx';
import { ConformalBanner } from '../components/ConformalBanner.tsx';
import { EvidenceCards } from '../components/EvidenceCards.tsx';
import { QCBadge } from '../components/QCBadge.tsx';
import type {
  AnalyzeResponse,
  AnatomicalSite,
  BackboneId,
  ScribeReport,
  Sex,
} from '../types/api.ts';

const API_BASE = 'http://localhost:8000';

const SITE_OPTIONS: Array<{ value: AnatomicalSite; label: string }> = [
  { value: 'torso', label: 'Torso (Non-acral)' },
  { value: 'head_neck', label: 'Head / Neck (Non-acral)' },
  { value: 'upper_extremity', label: 'Upper Extremity (Non-acral)' },
  { value: 'lower_extremity', label: 'Lower Extremity (Non-acral)' },
  { value: 'anogenital_cutaneous', label: 'Anogenital Cutaneous (Non-acral)' },
  { value: 'other_cutaneous', label: 'Other Cutaneous (Non-acral)' },
  { value: 'palm', label: 'Palm (Acral Glabrous -> BRAAFF)' },
  { value: 'sole', label: 'Sole (Acral Glabrous -> BRAAFF)' },
  { value: 'subungual', label: 'Subungual (Out of Scope Referral)' },
  { value: 'mucosal', label: 'Mucosal (Out of Scope Referral)' },
];

export function WorkbenchView() {
  const [dermImage, setDermImage] = useState<string | null>(null);
  const [clinImage, setClinImage] = useState<string | null>(null);
  const [backboneId, setBackboneId] = useState<BackboneId>('dermfm_zero');
  const [age, setAge] = useState<string>('52');
  const [sex, setSex] = useState<Sex>('female');
  const [anatomicalSite, setAnatomicalSite] = useState<AnatomicalSite>('torso');
  const [fstClinician, setFstClinician] = useState<string>('');

  const [loading, setLoading] = useState(false);
  const [scribeLoading, setScribeLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [scribeError, setScribeError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [scribeReport, setScribeReport] = useState<ScribeReport | null>(null);

  const handleFile =
    (setter: (val: string | null) => void) => (e: ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onloadend = () => {
        setter(typeof reader.result === 'string' ? reader.result : null);
        setError(null);
        setResult(null);
        setScribeReport(null);
      };
      reader.readAsDataURL(file);
    };

  const handleAnalyze = async () => {
    if (!dermImage && !clinImage) return;
    setLoading(true);
    setError(null);
    setScribeError(null);
    setResult(null);
    setScribeReport(null);

    try {
      const parsedAge = age.trim() === '' ? null : Number(age);
      const parsedFst = fstClinician.trim() === '' ? null : Number(fstClinician);
      const res = await fetch(`${API_BASE}/api/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          derm_image_base64: dermImage,
          clin_image_base64: clinImage,
          backbone_id: backboneId,
          metadata: {
            age: parsedAge,
            sex,
            anatomical_site: anatomicalSite,
            fst_clinician: parsedFst,
          },
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Analysis failed (${res.status})`);
      }
      const data: AnalyzeResponse = await res.json();
      setResult(data);
      setLoading(false);

      if (data.triage_action !== 'RETAKE_REQUIRED') {
        setScribeLoading(true);
        try {
          const sRes = await fetch(`${API_BASE}/api/scribe`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ analysis: data }),
          });
          if (!sRes.ok) {
            throw new Error(`Clinical scribe failed (${sRes.status})`);
          }
          const sData: ScribeReport = await sRes.json();
          setScribeReport(sData);
        } catch (sErr) {
          setScribeError(sErr instanceof Error ? sErr.message : 'Clinical scribe failed.');
        } finally {
          setScribeLoading(false);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to reach diagnostic backend.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid gap-6 lg:grid-cols-[360px_1fr]">
      {/* Left Input Sidebar */}
      <aside className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs self-start">
        <h2 className="text-base font-semibold text-slate-900">Dual-View Input &amp; Metadata</h2>
        <p className="mt-1 text-xs text-slate-500">
          Supply dermoscopic, clinical, or paired imagery. Anatomical domain and modality are
          derived deterministically.
        </p>

        <div className="mt-4 space-y-4">
          {/* Dermoscopic Upload */}
          <div>
            <div className="mb-1 flex items-center justify-between text-xs font-medium text-slate-700">
              <span>Dermoscopic Image</span>
              {dermImage && (
                <button
                  type="button"
                  onClick={() => setDermImage(null)}
                  className="text-rose-600 hover:underline"
                >
                  Clear
                </button>
              )}
            </div>
            <label className="flex min-h-28 cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 bg-slate-50 p-2 text-center hover:border-slate-500">
              {dermImage ? (
                <img src={dermImage} alt="Dermoscopic preview" className="max-h-36 rounded object-contain" />
              ) : (
                <span className="text-xs text-slate-500">Upload dermoscopy image (optional)</span>
              )}
              <input type="file" accept="image/*" className="hidden" onChange={handleFile(setDermImage)} />
            </label>
          </div>

          {/* Clinical Upload */}
          <div>
            <div className="mb-1 flex items-center justify-between text-xs font-medium text-slate-700">
              <span>Clinical Close-Up Image</span>
              {clinImage && (
                <button
                  type="button"
                  onClick={() => setClinImage(null)}
                  className="text-rose-600 hover:underline"
                >
                  Clear
                </button>
              )}
            </div>
            <label className="flex min-h-28 cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 bg-slate-50 p-2 text-center hover:border-slate-500">
              {clinImage ? (
                <img src={clinImage} alt="Clinical close-up preview" className="max-h-36 rounded object-contain" />
              ) : (
                <span className="text-xs text-slate-500">Upload clinical photo (optional)</span>
              )}
              <input type="file" accept="image/*" className="hidden" onChange={handleFile(setClinImage)} />
            </label>
          </div>

          {/* Backbone Toggle */}
          <div>
            <label htmlFor="wb-backbone" className="block text-xs font-medium text-slate-700">
              Vision Foundation Backbone
            </label>
            <select
              id="wb-backbone"
              value={backboneId}
              onChange={(e) => setBackboneId(e.target.value as BackboneId)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
            >
              <option value="dermfm_zero">DermFM-Zero (ViT-L/16)</option>
              <option value="dermlip_panderm">DermLIP-PanDerm (ViT-B/16)</option>
              <option value="dinov2_vitb14">DINOv2 Baseline (ViT-B/14)</option>
            </select>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label htmlFor="wb-age" className="block text-xs font-medium text-slate-700">
                Age
              </label>
              <input
                id="wb-age"
                type="number"
                min={0}
                max={120}
                value={age}
                onChange={(e) => setAge(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900"
              />
            </div>
            <div>
              <label htmlFor="wb-sex" className="block text-xs font-medium text-slate-700">
                Sex
              </label>
              <select
                id="wb-sex"
                value={sex}
                onChange={(e) => setSex(e.target.value as Sex)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
              >
                <option value="female">Female</option>
                <option value="male">Male</option>
                <option value="unknown">Unknown</option>
              </select>
            </div>
          </div>

          <div>
            <label htmlFor="wb-site" className="block text-xs font-medium text-slate-700">
              Anatomical Site (3-Way Deterministic Router)
            </label>
            <select
              id="wb-site"
              value={anatomicalSite}
              onChange={(e) => setAnatomicalSite(e.target.value as AnatomicalSite)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
            >
              {SITE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="wb-fst" className="block text-xs font-medium text-slate-700">
              Clinician Fitzpatrick Type (Conformal/Retrieval Only)
            </label>
            <select
              id="wb-fst"
              value={fstClinician}
              onChange={(e) => setFstClinician(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
            >
              <option value="">Unknown / Not Graded</option>
              <option value="1">FST I</option>
              <option value="2">FST II</option>
              <option value="3">FST III</option>
              <option value="4">FST IV</option>
              <option value="5">FST V</option>
              <option value="6">FST VI</option>
            </select>
          </div>

          <button
            type="button"
            disabled={(!dermImage && !clinImage) || loading || scribeLoading}
            onClick={handleAnalyze}
            className="w-full rounded-lg bg-slate-900 px-4 py-2.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {loading ? 'Running Gated Inference…' : scribeLoading ? 'Generating Scribe Report…' : 'Run Modality-Aware Analysis'}
          </button>
        </div>
      </aside>

      {/* Right Results Column */}
      <div className="space-y-4">
        {error && (
          <div role="alert" className="rounded-xl border border-rose-300 bg-rose-50 p-4 text-xs text-rose-900">
            {error}
          </div>
        )}

        {result ? (
          <>
            <ConformalBanner
              triageAction={result.triage_action}
              pMal={result.p_mal}
              conformal={result.conformal}
            />
            <QCBadge qc={result.qc} />
            <ConceptChart concepts={result.concepts} />

            {result.class_11_probs && (
              <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                <h3 className="text-sm font-semibold text-slate-900">
                  MILK10k 11-Class Differential ({result.predicted_11class?.toUpperCase()})
                </h3>
                <div className="mt-2.5 grid grid-cols-2 gap-x-6 gap-y-1 text-xs sm:grid-cols-3">
                  {Object.entries(result.class_11_probs)
                    .sort(([, a], [, b]) => (b ?? 0) - (a ?? 0))
                    .map(([cls, prob]) => (
                      <div key={cls} className="flex justify-between py-0.5">
                        <span className="font-medium uppercase text-slate-600">{cls}</span>
                        <span className="tabular-nums font-semibold text-slate-900">
                          {((prob ?? 0) * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                </div>
              </section>
            )}

            <EvidenceCards
              retrieval={result.retrieval}
              scribeReport={scribeReport}
              scribeLoading={scribeLoading}
              scribeError={scribeError}
            />
          </>
        ) : (
          <section className="flex min-h-80 flex-col items-center justify-center rounded-xl border border-slate-200 bg-white p-8 text-center shadow-xs">
            <h3 className="text-base font-semibold text-slate-900">Research Workbench Ready</h3>
            <p className="mt-1.5 max-w-md text-xs text-slate-500">
              Upload a dermoscopic image, clinical close-up, or paired images on the left to inspect
              ROI-scoped QC, modality-separated Mondrian conformal prediction sets, dermoscopic
              concept CIs, whitened FAISS phenotype retrieval, and evidence-locked citations.
            </p>
          </section>
        )}
      </div>
    </div>
  );
}
