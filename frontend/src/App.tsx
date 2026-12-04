import { useState } from 'react';
import { ReaderStudyView } from './views/ReaderStudyView.tsx';
import { WorkbenchView } from './views/WorkbenchView.tsx';

type ActiveTab = 'workbench' | 'study';

function App() {
  const [tab, setTab] = useState<ActiveTab>('workbench');

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-6 py-3.5">
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-widest text-slate-500">
              SkinCancerMk2 v2
            </p>
            <h1 className="text-base font-semibold tracking-tight text-slate-900">
              Modality-Aware Safety-Guaranteed Clinical Decision Support
            </h1>
          </div>

          <nav className="flex gap-2" aria-label="Workspace navigation">
            <button
              type="button"
              onClick={() => setTab('workbench')}
              className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                tab === 'workbench'
                  ? 'bg-slate-900 text-white'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              Research Workbench
            </button>
            <button
              type="button"
              onClick={() => setTab('study')}
              className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                tab === 'study'
                  ? 'bg-slate-900 text-white'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              Clinician Reader Study
            </button>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-6">
        {tab === 'workbench' ? <WorkbenchView /> : <ReaderStudyView />}
      </main>
    </div>
  );
}

export default App;
