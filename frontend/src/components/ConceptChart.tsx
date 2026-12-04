import type { ConceptChecklistResult } from '../types/api.ts';

interface ConceptChartProps {
  concepts: ConceptChecklistResult;
}

export function ConceptChart({ concepts }: ConceptChartProps) {
  if (concepts.checklist_used === 'NONE_CLINICAL_ONLY') {
    return (
      <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <h3 className="text-sm font-semibold text-slate-900">Dermoscopic Concept Checklist</h3>
        <p className="mt-1.5 text-xs text-slate-600">
          Checklist omitted (<code className="font-mono">NONE_CLINICAL_ONLY</code>): subsurface
          Derm7pt and BRAAFF criteria require dermoscopic imagery and are disabled for clinical
          close-up inputs.
        </p>
      </section>
    );
  }

  if (concepts.checklist_used === 'NONE_OUT_OF_SCOPE') {
    return (
      <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <h3 className="text-sm font-semibold text-slate-900">Dermoscopic Concept Checklist</h3>
        <p className="mt-1.5 text-xs text-slate-600">
          Checklist omitted (<code className="font-mono">NONE_OUT_OF_SCOPE</code>): nail/mucosal
          lesions require specialist clinical evaluation.
        </p>
      </section>
    );
  }

  const title =
    concepts.checklist_used === 'BRAAFF'
      ? 'Acral Glabrous BRAAFF Checklist (Platt 95% CI)'
      : 'Non-Acral 7-Point Checklist (Platt 95% CI)';

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        {concepts.braaff_expected_score !== null && (
          <span className="rounded-md bg-slate-100 px-2.5 py-1 text-xs font-semibold text-slate-800">
            Expected BRAAFF Score: {concepts.braaff_expected_score.toFixed(2)}
          </span>
        )}
      </div>

      <div className="mt-3 space-y-2.5">
        {concepts.concepts.map((item) => {
          const pct = Math.round(item.probability * 100);
          return (
            <div key={item.name} className="text-xs">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-slate-800">
                  {item.name.replaceAll('_', ' ')}
                  {item.weight !== null && (
                    <span className="ml-1.5 rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold text-slate-600">
                      w={item.weight > 0 ? `+${item.weight}` : item.weight}
                    </span>
                  )}
                </span>
                <span className="tabular-nums text-slate-600">
                  {pct}%{' '}
                  <span className="text-slate-400">
                    [{(item.ci_low * 100).toFixed(0)}–{(item.ci_high * 100).toFixed(0)}%]
                  </span>
                </span>
              </div>
              <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className="h-full rounded-full bg-slate-800 transition-all"
                  style={{ width: `${pct}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
