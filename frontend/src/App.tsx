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
  const [result, setResult] = useState<any>(null);

  const handleImageUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const reader = new FileReader();
      reader.onloadend = () => {
        setImage(reader.result as string);
      };
      reader.readAsDataURL(file);
    }
  };

  const handleAnalyze = async () => {
    if (!image) return;
    setLoading(true);
    try {
      const res = await fetch('http://localhost:8000/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_base64: image,
          metadata: metadata
        })
      });
      const data = await res.json();
      setResult(data);
    } catch (err) {
      console.error(err);
    }
    setLoading(false);
  };

  return (
    <div className="min-h-screen bg-slate-900 text-slate-200 p-8 font-sans">
      <header className="max-w-6xl mx-auto mb-12 text-center">
        <h1 className="text-4xl font-extrabold text-transparent bg-clip-text bg-gradient-to-r from-blue-400 to-emerald-400 mb-4 tracking-tight">
          MAGNUM OPUS
        </h1>
        <p className="text-slate-400 text-lg">AI-Powered Multi-Modal Skin Cancer Diagnosis</p>
      </header>

      <main className="max-w-6xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-8">
        
        {/* Input Panel */}
        <div className="lg:col-span-4 bg-slate-800 rounded-2xl p-6 shadow-2xl border border-slate-700/50 backdrop-blur-sm">
          <h2 className="text-xl font-bold mb-6 text-slate-100 flex items-center gap-2">
            <span className="bg-blue-500 w-2 h-6 rounded-full inline-block"></span> Patient Data
          </h2>
          
          <div className="space-y-5">
            {/* Image Upload */}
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

            {/* Metadata Form */}
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-sm font-medium text-slate-400 mb-1">Age</label>
                <input 
                  type="number" 
                  value={metadata.age} 
                  onChange={e => setMetadata({...metadata, age: Number(e.target.value)})}
                  className="w-full bg-slate-900 border border-slate-700 rounded-lg px-4 py-2 focus:ring-2 focus:ring-blue-500 outline-none transition-all"
                />
              </div>
              <div>
                <label className="block text-sm font-medium text-slate-400 mb-1">Sex</label>
                <select 
                  value={metadata.sex} 
                  onChange={e => setMetadata({...metadata, sex: e.target.value})}
                  className="w-full bg-slate-900 border border-slate-700 rounded-lg px-4 py-2 focus:ring-2 focus:ring-blue-500 outline-none transition-all"
                >
                  <option value="male">Male</option>
                  <option value="female">Female</option>
                </select>
              </div>
            </div>

            <div>
              <label className="block text-sm font-medium text-slate-400 mb-1">Anatomical Site</label>
              <select 
                value={metadata.anatomical_site} 
                onChange={e => setMetadata({...metadata, anatomical_site: e.target.value})}
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-4 py-2 focus:ring-2 focus:ring-blue-500 outline-none transition-all"
              >
                <option value="torso">Torso</option>
                <option value="head">Head</option>
                <option value="arm">Arm</option>
                <option value="leg">Leg</option>
              </select>
            </div>

            <div>
              <label className="block text-sm font-medium text-slate-400 mb-1">Fitzpatrick Skin Type (1-6)</label>
              <input 
                type="number" min="1" max="6"
                value={metadata.fitzpatrick_skin_type} 
                onChange={e => setMetadata({...metadata, fitzpatrick_skin_type: Number(e.target.value)})}
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-4 py-2 focus:ring-2 focus:ring-blue-500 outline-none transition-all"
              />
            </div>

            <button 
              onClick={handleAnalyze} 
              disabled={!image || loading}
              className={`w-full py-3 rounded-xl font-bold text-lg shadow-lg transition-all ${!image || loading ? 'bg-slate-700 text-slate-500 cursor-not-allowed' : 'bg-gradient-to-r from-blue-500 to-emerald-500 hover:from-blue-400 hover:to-emerald-400 text-white hover:-translate-y-1 hover:shadow-xl'}`}
            >
              {loading ? (
                <span className="flex items-center justify-center gap-2">
                  <svg className="animate-spin h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path></svg>
                  Analyzing...
                </span>
              ) : 'Run Diagnostics'}
            </button>
          </div>
        </div>

        {/* Results Panel */}
        <div className="lg:col-span-8 space-y-6">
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
                  <span className="text-slate-400 text-sm font-medium">Fractal Dimension (Border)</span>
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
                  <div className="bg-slate-900 p-3 border-b border-slate-700/50">
                    <h4 className="text-sm font-bold text-slate-300 text-center">MedSAM Segmentation Mask</h4>
                  </div>
                  <img src={result.visuals.medsam_mask_base64} alt="Mask" className="w-full h-64 object-contain p-4" />
                </div>
                <div className="bg-slate-800 rounded-xl overflow-hidden border border-slate-700/50">
                  <div className="bg-slate-900 p-3 border-b border-slate-700/50">
                    <h4 className="text-sm font-bold text-slate-300 text-center">Attention Rollout Heatmap</h4>
                  </div>
                  <img src={result.visuals.attention_rollout_heatmap_base64} alt="Heatmap" className="w-full h-64 object-contain p-4" />
                </div>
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
