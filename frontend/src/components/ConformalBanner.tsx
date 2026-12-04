import type { ConformalResult, TriageAction } from '../types/api.ts';

interface ConformalBannerProps {
  triageAction: TriageAction;
  pMal: number | null;
  conformal: ConformalResult | null;
}

const ACTION_META: Record<TriageAction, { container: string; pill: string; title: string }> = {
  HIGH_RISK_BIOPSY_RECOMMENDED: {
    container: 'border-rose-300 bg-rose-50 text-rose-950',
    pill: 'bg-rose-600 text-white',
    title: 'High Risk — Biopsy Recommended',
  },
  LOW_RISK_MONITOR: {
    container: 'border-emerald-300 bg-emerald-50 text-emerald-950',
    pill: 'bg-emerald-600 text-white',
    title: 'Low Risk — Clinical Monitoring',
  },
  CONFORMAL_ABSTAIN_SPECIALIST_REFERRAL: {
    container: 'border-amber-300 bg-amber-50 text-amber-950',
    pill: 'bg-amber-600 text-white',
    title: 'Conformal Abstention — Specialist Referral',
  },
  OUT_OF_SCOPE_SPECIALIST_REFERRAL: {
    container: 'border-purple-300 bg-purple-50 text-purple-950',
    pill: 'bg-purple-700 text-white',
    title: 'Out of Scope (Nail / Mucosal) — Specialist Referral',
  },
  RETAKE_REQUIRED: {
    container: 'border-slate-300 bg-slate-100 text-slate-900',
    pill: 'bg-slate-700 text-white',
    title: 'Image Retake Required',
  },
};

export function ConformalBanner({ triageAction, pMal, conformal }: ConformalBannerProps) {
  const meta = ACTION_META[triageAction];

  return (
    <section className={`rounded-xl border p-5 shadow-xs ${meta.container}`}>
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <span className={`inline-block rounded-md px-2.5 py-1 text-xs font-semibold uppercase tracking-wide ${meta.pill}`}>
            {triageAction}
          </span>
          <h2 className="mt-2 text-lg font-semibold">{meta.title}</h2>
        </div>

        {pMal !== null && (
          <div className="text-right">
            <p className="text-xs font-medium opacity-75">Calibrated P(Malignant)</p>
            <p className="text-2xl font-bold tabular-nums">{(pMal * 100).toFixed(1)}%</p>
          </div>
        )}
      </div>

      {conformal && (
        <div className="mt-4 grid gap-3 border-t border-black/10 pt-3 text-xs sm:grid-cols-2">
          <div>
            <span className="font-semibold">Conformal Prediction Set: </span>
            {conformal.prediction_set.length > 0 ? (
              <span className="inline-flex gap-1.5">
                {conformal.prediction_set.map((lbl) => (
                  <span
                    key={lbl}
                    className="rounded bg-white/80 px-2 py-0.5 font-semibold uppercase text-slate-900"
                  >
                    {lbl}
                  </span>
                ))}
              </span>
            ) : (
              <span className="font-semibold">Empty Set (Abstain)</span>
            )}
            <p className="mt-1 opacity-80">Stratum: {conformal.stratum_key}</p>
          </div>

          <div className="sm:text-right">
            <p>
              α_fn={conformal.alpha_fn.toFixed(2)} (n_mal={conformal.n_cal_malignant}) · α_fp=
              {conformal.alpha_fp.toFixed(2)} (n_ben={conformal.n_cal_benign})
            </p>
            <p className="mt-1 opacity-80">
              q̂_mal={conformal.q_hat_malignant.toFixed(3)} · q̂_ben={conformal.q_hat_benign.toFixed(3)}
            </p>
          </div>
        </div>
      )}

      {conformal?.small_sample_clamped && (
        <p className="mt-2.5 rounded-md bg-white/70 px-3 py-1.5 text-xs font-medium text-amber-900">
          Small-sample conformal safeguard active (n_cal &lt; ceil(1/α) − 1): quantile clamped to 1.0 without majority shrinkage.
        </p>
      )}
    </section>
  );
}
