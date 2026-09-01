import React, { useState } from 'react';

function App() {
  const [image, setImage] = useState<string | null>(null);
  const [metadata, setMetadata] = useState({
    age: 45,
    sex: 'male',
    anatomical_site: 'torso',
    fitzpatrick_skin_type: 2
  });
  
  const [loading, setLoading] = useState(false);
  const [simLoading, setSimLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  
  const [result, setResult] = useState<any>(null);
  const [report, setReport] = useState<any>(null);
  const [simulation, setSimulation] = useState<any>(null);

  const handleImageUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const reader = new FileReader();
      reader.onloadend = () => {
        setImage(reader.result as string);
        // Reset state on new image
        setError(null);
        setResult(null);
        setReport(null);
        setSimulation(null);
      };
      reader.readAsDataURL(file);
    }
  };

  const handleAnalyze = async () => {
    if (!image) return;
    setLoading(true);
    setError(null);
    setResult(null);
    setReport(null);
    setSimulation(null);
    
    try {
      const res = await fetch('http://localhost:8000/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_base64: image, metadata: metadata })
      });
      const data = await res.json();
      if (!res.ok || data.status !== 'success') {
        throw new Error(data.detail || 'Diagnostic analysis encountered an error on the server.');
      }
      setResult(data);

      try {
        const scribeRes = await fetch('http://localhost:8000/api/scribe', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            diagnostic_metrics: {
              predicted_class: data.classification.predicted_class,
              confidence_score: data.classification.confidence_score,
              asymmetry_index: data.quantitative_xai.asymmetry_index,
              fractal_dimension: data.quantitative_xai.fractal_dimension,
              color_clusters: data.quantitative_xai.color_clusters
            }
          })
        });
        const scribeData = await scribeRes.json();
        if (scribeData.status === 'success') {
          setReport(scribeData.report);
        }
      } catch (scribeErr) {
        console.warn('Scribe generation skipped:', scribeErr);
      }
    } catch (err: any) {
      console.error('Analyze error:', err);
      setError(err.message || 'Failed to connect to diagnostic server.');
    } finally {
      setLoading(false);
    }
  };

  const handleSimulate = async () => {
    if (!image || !result) return;
    setSimLoading(true);
    try {
      const res = await fetch('http://localhost:8000/api/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_base64: image,
          mask_base64: result.visuals.medsam_mask_base64
        })
      });
      const data = await res.json();
      if (data.status === 'success') {
        setSimulation(data.prognosis);
      } else {
        alert(data.detail || 'Simulation failed.');
      }
    } catch (err: any) {
      console.error(err);
      alert('Prognosis simulation error: ' + (err.message || 'Server error'));
    }
    setSimLoading(false);
  };

  return (
    <div className="min-h-screen bg-slate-900 text-slate-200 p-8 font-sans">
      <header className="max-w-6xl mx-auto mb-12 text-center">
        <h1 className="text-4xl font-extrabold text-transparent bg-clip-text bg-gradient-to-r from-blue-400 to-emerald-400 mb-4 tracking-tight">
          MAGNUM OPUS
        </h1>
        <p className="text-slate-400 text-lg">AI-Powered Multi-Modal Skin Cancer Diagnosis & Prognosis</p>
      </header>

      <main className="max-w-6xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-8">
        
        {/* Input Panel */}
        <div className="lg:col-span-4 space-y-6">
          <div className="bg-slate-800 rounded-2xl p-6 shadow-2xl border border-slate-700/50 backdrop-blur-sm">
            <h2 className="text-xl font-bold mb-6 text-slate-100 flex items-center gap-2">
              <span className="bg-blue-500 w-2 h-6 rounded-full inline-block"></span> Patient Data
            </h2>
            
            <div className="space-y-5">
              <div className="border-2 border-dashed border-slate-600 rounded-xl p-4 text-center hover:border-blue-400 transition-colors cursor-pointer group">
                <label className="cursor-pointer block w-full h-full">
                  {image ? (
                    <img src={image} alt="Upload" className="mx-auto max-h-48 rounded shadow-md group-hover:opacity-90 transition-opacity" />
                  ) : (
                    <div className="py-8">
                      <p className="text-slate-400 group-hover:text-blue-300">Click to upload lesion image</p>
                    </div>
                  )}
                  <input type="file" className="hidden" accept="image/*" onChange={handleImageUpload} />
                </label>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="block text-sm font-medium text-slate-400 mb-1">Age</label>
                  <input type="number" value={metadata.age} onChange={e => setMetadata({...metadata, age: Number(e.target.value)})} className="w-full bg-slate-900 border border-slate-700 rounded-lg px-4 py-2 focus:ring-2 focus:ring-blue-500 outline-none transition-all" />
                </div>
                <div>
                  <label className="block text-sm font-medium text-slate-400 mb-1">Sex</label>
                  <select value={metadata.sex} onChange={e => setMetadata({...metadata, sex: e.target.value})} className="w-full bg-slate-900 border border-slate-700 rounded-lg px-4 py-2 focus:ring-2 focus:ring-blue-500 outline-none transition-all">
                    <option value="male">Male</option>
                    <option value="female">Female</option>
                  </select>
                </div>
              </div>

              <div>
                <label className="block text-sm font-medium text-slate-400 mb-1">Anatomical Site</label>
                <select value={metadata.anatomical_site} onChange={e => setMetadata({...metadata, anatomical_site: e.target.value})} className="w-full bg-slate-900 border border-slate-700 rounded-lg px-4 py-2 focus:ring-2 focus:ring-blue-500 outline-none transition-all">
                  <option value="torso">Torso</option>
                  <option value="head">Head</option>
                  <option value="arm">Arm</option>
                  <option value="leg">Leg</option>
                </select>
              </div>

              <div>
                <label className="block text-sm font-medium text-slate-400 mb-1">Fitzpatrick Type (1-6)</label>
                <input type="number" min="1" max="6" value={metadata.fitzpatrick_skin_type} onChange={e => setMetadata({...metadata, fitzpatrick_skin_type: Number(e.target.value)})} className="w-full bg-slate-900 border border-slate-700 rounded-lg px-4 py-2 focus:ring-2 focus:ring-blue-500 outline-none transition-all" />
              </div>

              <button 
                onClick={handleAnalyze} 
                disabled={!image || loading}
                className={`w-full py-3 rounded-xl font-bold text-lg shadow-lg transition-all ${!image || loading ? 'bg-slate-700 text-slate-500 cursor-not-allowed' : 'bg-gradient-to-r from-blue-500 to-emerald-500 hover:from-blue-400 hover:to-emerald-400 text-white hover:-translate-y-1 hover:shadow-xl'}`}
              >
                {loading ? 'Processing...' : 'Run Diagnostics'}
              </button>
            </div>
          </div>
        </div>

        {/* Results Panel */}
        <div className="lg:col-span-8 space-y-6">
          {error && (
            <div className="bg-red-900/30 border border-red-500/60 text-red-200 p-4 rounded-2xl flex items-center gap-3">
              <span className="text-2xl">⚠️</span>
              <div>
                <p className="font-bold text-red-300">Diagnostics Error</p>
                <p className="text-sm text-red-200">{error}</p>
              </div>
            </div>
          )}
          {result ? (
            <>
              {/* Classification Banner */}
              <div className={`rounded-2xl p-6 shadow-2xl border flex items-center justify-between ${result.classification.predicted_class === 'Melanoma' ? 'bg-red-900/20 border-red-500/50' : 'bg-emerald-900/20 border-emerald-500/50'}`}>
                <div>
                  <h3 className="text-slate-400 font-medium mb-1">Dual-Stream Prediction</h3>
                  <div className={`text-4xl font-extrabold ${result.classification.predicted_class === 'Melanoma' ? 'text-red-400' : 'text-emerald-400'}`}>
                    {result.classification.predicted_class}
                  </div>
                </div>
                <div className="text-right">
                  <h3 className="text-slate-400 font-medium mb-1">Confidence</h3>
                  <div className="text-3xl font-bold text-white">
                    {(result.classification.confidence_score * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              {/* ABCDE Metrics */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <div className="bg-slate-800 rounded-xl p-5 border border-slate-700/50 flex flex-col items-center justify-center">
                  <span className="text-slate-400 text-sm font-medium">Asymmetry Index</span>
                  <span className="text-3xl font-bold text-blue-400 mt-2">{result.quantitative_xai.asymmetry_index}</span>
                </div>
                <div className="bg-slate-800 rounded-xl p-5 border border-slate-700/50 flex flex-col items-center justify-center">
                  <span className="text-slate-400 text-sm font-medium">Fractal Dimension</span>
                  <span className="text-3xl font-bold text-purple-400 mt-2">{result.quantitative_xai.fractal_dimension}</span>
                </div>
                <div className="bg-slate-800 rounded-xl p-5 border border-slate-700/50 flex flex-col items-center justify-center">
                  <span className="text-slate-400 text-sm font-medium">Color Clusters</span>
                  <span className="text-3xl font-bold text-amber-400 mt-2">{result.quantitative_xai.color_clusters}</span>
                </div>
              </div>

              {/* Visual Overlays */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="bg-slate-800 rounded-xl overflow-hidden border border-slate-700/50">
                  <div className="bg-slate-900 p-3 border-b border-slate-700/50 text-center"><h4 className="text-sm font-bold text-slate-300">MedSAM Mask</h4></div>
                  <img src={result.visuals.medsam_mask_base64} alt="Mask" className="w-full h-64 object-contain p-4" />
                </div>
                <div className="bg-slate-800 rounded-xl overflow-hidden border border-slate-700/50">
                  <div className="bg-slate-900 p-3 border-b border-slate-700/50 text-center"><h4 className="text-sm font-bold text-slate-300">Attention Rollout</h4></div>
                  <img src={result.visuals.attention_rollout_heatmap_base64} alt="Heatmap" className="w-full h-64 object-contain p-4" />
                </div>
              </div>

              {/* Prognosis Simulator */}
              <div className="bg-slate-800 rounded-2xl p-6 border border-slate-700/50 shadow-2xl mt-8">
                <div className="flex justify-between items-center mb-6">
                  <h2 className="text-xl font-bold text-slate-100 flex items-center gap-2">
                    <span className="bg-purple-500 w-2 h-6 rounded-full inline-block"></span> Edge-Guided Prognosis Simulator
                  </h2>
                  <button 
                    onClick={handleSimulate} 
                    disabled={simLoading || !result}
                    className={`px-6 py-2 rounded-lg font-bold shadow transition-all ${simLoading ? 'bg-slate-700 text-slate-500 cursor-not-allowed' : 'bg-purple-600 hover:bg-purple-500 text-white hover:shadow-lg hover:-translate-y-0.5'}`}
                  >
                    {simLoading ? 'Simulating Growth...' : 'Simulate Lesion Growth'}
                  </button>
                </div>

                {simLoading && (
                   <div className="py-12 flex flex-col items-center justify-center text-purple-400">
                     <svg className="animate-spin h-10 w-10 mb-4" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path></svg>
                     <p>Loading Stable Diffusion & ControlNet... (This takes a moment)</p>
                   </div>
                )}

                {simulation && !simLoading && (
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    <div className="text-center">
                      <span className="inline-block px-3 py-1 bg-slate-900 rounded-full text-xs font-bold text-slate-400 mb-3">Current</span>
                      <img src={image as string} alt="Original" className="w-full h-48 object-cover rounded-lg border border-slate-700" />
                    </div>
                    <div className="text-center">
                      <span className="inline-block px-3 py-1 bg-purple-900/40 border border-purple-700/50 rounded-full text-xs font-bold text-purple-300 mb-3">+6 Months Simulation</span>
                      <img src={simulation.month_6_base64} alt="+6 Months" className="w-full h-48 object-cover rounded-lg border border-slate-700" />
                    </div>
                    <div className="text-center">
                      <span className="inline-block px-3 py-1 bg-red-900/40 border border-red-700/50 rounded-full text-xs font-bold text-red-300 mb-3">+12 Months Simulation</span>
                      <img src={simulation.month_12_base64} alt="+12 Months" className="w-full h-48 object-cover rounded-lg border border-slate-700" />
                    </div>
                  </div>
                )}
              </div>

              {/* Clinical Report (RAG) */}
              <div className="bg-slate-800 rounded-2xl p-6 border border-slate-700/50 shadow-2xl mt-8">
                <h2 className="text-xl font-bold mb-4 text-slate-100 flex items-center gap-2">
                  <span className="bg-amber-500 w-2 h-6 rounded-full inline-block"></span> Evidence-Based Clinical Scribe
                </h2>
                {report ? (
                  <div className="space-y-4 text-slate-300 text-sm">
                    <div className="bg-slate-900 p-4 rounded-xl border border-slate-700/50"><strong className="text-amber-400 block mb-1">Summary:</strong> {report.summary}</div>
                    <div className="bg-slate-900 p-4 rounded-xl border border-slate-700/50"><strong className="text-amber-400 block mb-1">Synthesis:</strong> {report.abcde_analysis}</div>
                  </div>
                ) : (
                  <p className="text-slate-500">Generating report...</p>
                )}
              </div>
            </>
          ) : (
            <div className="h-full min-h-[400px] flex items-center justify-center bg-slate-800/50 rounded-2xl border border-slate-700/30 border-dashed">
              <p className="text-slate-500 font-medium">Upload an image and run diagnostics to see results.</p>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
