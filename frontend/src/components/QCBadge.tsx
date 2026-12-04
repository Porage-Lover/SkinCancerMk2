import { useState } from 'react';
import type { QCGateResult, QCStatus } from '../types/api.ts';

interface QCBadgeProps {
  qc: QCGateResult;
}

const STATUS_STYLES: Record<QCStatus, { badge: string; border: string; label: string }> = {
  PASS: {
    badge: 'bg-emerald-100 text-emerald-800 border-emerald-200',
    border: 'border-emerald-200 bg-white',
    label: 'QC Pass',
  },
  SHORTCUT_ARTIFACT_WARNING: {
    badge: 'bg-amber-100 text-amber-800 border-amber-200',
    border: 'border-amber-300 bg-amber-50/40',
    label: 'Shortcut Artifact Warning',
  },
  RETAKE_REQUIRED: {
    badge: 'bg-rose-100 text-rose-800 border-rose-200',
    border: 'border-rose-300 bg-rose-50/40',
    label: 'Retake Required',
  },
};

export function QCBadge({ qc }: QCBadgeProps) {
  const [showOverlay, setShowOverlay] = useState(false);
  const style = STATUS_STYLES[qc.status];

  return (
    <section className={`rounded-xl border p-4 shadow-xs ${style.border}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${style.badge}`}>
            {style.label}
          </span>
          <span className="text-xs text-slate-500">
            ROI Area {(qc.mask_area_ratio * 100).toFixed(1)}%
            {qc.sigma_roi_sq !== null ? ` · Sharpness σ² ${qc.sigma_roi_sq.toFixed(1)}` : ''}
            {qc.q_art !== null ? ` · Artifact Score ${qc.q_art.toFixed(2)}` : ''}
          </span>
        </div>

        {qc.mask_overlay_base64 && (
          <button
            type="button"
            onClick={() => setShowOverlay((prev) => !prev)}
            className="rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            {showOverlay ? 'Hide MedSAM ROI' : 'Show MedSAM ROI'}
          </button>
        )}
      </div>

      {qc.flagged_artifacts.length > 0 && (
        <div className="mt-2.5 flex flex-wrap gap-1.5">
          {qc.flagged_artifacts.map((artifact) => (
            <span
              key={artifact}
              className="rounded-md bg-slate-100 px-2 py-0.5 text-xs font-medium text-slate-700"
            >
              Flagged: {artifact}
            </span>
          ))}
        </div>
      )}

      {showOverlay && qc.mask_overlay_base64 && (
        <div className="mt-3 overflow-hidden rounded-lg border border-slate-200 bg-slate-950/5 p-2">
          <img
            src={qc.mask_overlay_base64}
            alt="MedSAM lesion ROI contour overlay"
            className="mx-auto max-h-56 rounded object-contain"
          />
        </div>
      )}
    </section>
  );
}
