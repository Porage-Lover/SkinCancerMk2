import type { RetrievalResult, ScribeReport } from '../types/api.ts';

interface EvidenceCardsProps {
  retrieval: RetrievalResult;
  scribeReport?: ScribeReport | null;
  scribeLoading?: boolean;
  scribeError?: string | null;
}

export function EvidenceCards({
  retrieval,
  scribeReport,
  scribeLoading = false,
  scribeError = null,
}: EvidenceCardsProps) {
  return (
    <div className="space-y-4">
      {/* Whitened FAISS Phenotype Retrieval */}
      <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-900">
            Whitened Biopsy-Proven Phenotype Reference (k=3)
          </h3>
          <span className="rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
            FST Filter: {retrieval.fst_filter_applied ? 'Applied' : 'Not Applied (Unavailable)'} · Cutoff{' '}
            {retrieval.cutoff_used.toFixed(2)}
          </span>
        </div>

        {retrieval.support_status === 'INSUFFICIENT_MATCHING_REFERENCE' ||
        retrieval.neighbors.length === 0 ? (
          <p className="mt-2.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
            <strong className="font-semibold text-slate-800">
              INSUFFICIENT_MATCHING_REFERENCE:
            </strong>{' '}
            Fewer than 3 stratum-matched biopsy-proven neighbors exceeded the calibrated similarity
            threshold.
          </p>
        ) : (
          <div className="mt-3 grid gap-2.5 sm:grid-cols-3">
            {retrieval.neighbors.map((nb) => (
              <div
                key={nb.lesion_uid}
                className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs"
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="font-semibold uppercase text-slate-900">{nb.dx_label}</span>
                  <span className="tabular-nums font-medium text-slate-600">
                    cos {nb.similarity.toFixed(3)}
                  </span>
                </div>
                <p className="mt-1 truncate text-[11px] text-slate-500">{nb.lesion_uid}</p>
                <p className="mt-0.5 text-[11px] text-slate-500">
                  {nb.source_dataset} · {nb.modality}
                  {nb.fst_clinician ? ` · FST ${nb.fst_clinician}` : ''}
                </p>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Evidence-Locked RAG Scribe */}
      <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-900">
            Guideline-Grounded Clinical Scribe (AAD / NCCN)
          </h3>
          {scribeReport && (
            <div className="flex gap-1.5">
              <span
                className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                  scribeReport.verified_substring_lock
                    ? 'bg-emerald-100 text-emerald-800'
                    : 'bg-rose-100 text-rose-800'
                }`}
              >
                {scribeReport.verified_substring_lock ? 'Substring Lock Verified' : 'Unverified'}
              </span>
              {scribeReport.used_deterministic_fallback && (
                <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-semibold text-amber-800">
                  Deterministic Fallback
                </span>
              )}
            </div>
          )}
        </div>

        {scribeLoading && (
          <p className="mt-2.5 text-xs text-slate-500">
            Retrieving NCCN/AAD guidelines and verifying numeric grounding…
          </p>
        )}

        {scribeError && !scribeLoading && (
          <p className="mt-2.5 text-xs text-rose-700">{scribeError}</p>
        )}

        {scribeReport && !scribeLoading && (
          <div className="mt-3 space-y-3 text-xs text-slate-700">
            <p className="leading-relaxed text-slate-800">{scribeReport.summary}</p>
            <ul className="list-disc space-y-1 pl-5">
              {scribeReport.evidence_summary_bullets.map((bullet, idx) => (
                <li key={idx}>{bullet}</li>
              ))}
            </ul>
            {scribeReport.citations.length > 0 && (
              <div className="space-y-1.5 border-t border-slate-100 pt-2.5">
                <p className="font-semibold text-slate-800">Verbatim Guideline Citations</p>
                {scribeReport.citations.map((cit) => (
                  <blockquote
                    key={cit.chunk_id}
                    className="rounded-md border-l-2 border-slate-300 bg-slate-50 px-3 py-2 text-[11px] text-slate-600"
                  >
                    <span className="font-semibold text-slate-800">
                      {cit.source_document}
                      {cit.page_label ? ` (p. ${cit.page_label})` : ''}:{' '}
                    </span>
                    “{cit.verbatim_excerpt}”
                  </blockquote>
                ))}
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
