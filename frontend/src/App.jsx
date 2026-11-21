import React, { useState, useEffect } from 'react';
import { Box, Sparkles, Network, Layers, CheckCircle2, AlertCircle, Info } from 'lucide-react';

import MeshViewer from './components/MeshViewer';
import UploadPanel from './components/UploadPanel';
import MetricsCard from './components/MetricsCard';
import PipelineStepper from './components/PipelineStepper';
import ArchitectureModal from './components/ArchitectureModal';

export default function App() {
  const [presets, setPresets] = useState([]);
  const [selectedPreset, setSelectedPreset] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [category, setCategory] = useState('airplane');

  const [currentJob, setCurrentJob] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [activeStage, setActiveStage] = useState(4);
  const [serverStatus, setServerStatus] = useState('checking'); // 'checking', 'connected', 'offline'
  const [isModalOpen, setIsModalOpen] = useState(false);

  // 1. Check Backend and Fetch Presets on Mount
  useEffect(() => {
    fetch('/health')
      .then((res) => res.json())
      .then(() => setServerStatus('connected'))
      .catch(() => setServerStatus('offline'));

    fetch('/api/v1/presets')
      .then((res) => res.json())
      .then((data) => {
        setPresets(data);
        if (data && data.length > 0) {
          setSelectedPreset(data[0]);
          setCategory(data[0].category);
          // Auto-trigger first preset so demo viewport is immediately populated with live model inference
          triggerReconstruction(data[0].id, null, data[0].category);
        }
      })
      .catch((err) => {
        console.error('Failed to load presets:', err);
      });
  }, []);

  const triggerReconstruction = async (presetId, file, cat) => {
    setIsProcessing(true);
    setActiveStage(1);

    const stageTimer1 = setTimeout(() => setActiveStage(2), 400);
    const stageTimer2 = setTimeout(() => setActiveStage(3), 800);
    const stageTimer3 = setTimeout(() => setActiveStage(4), 1200);

    try {
      const formData = new FormData();
      if (file) {
        formData.append('file', file);
      } else if (presetId) {
        formData.append('preset_id', presetId);
      }
      formData.append('object_category', cat || category);

      const response = await fetch('/api/v1/reconstructions', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || 'Reconstruction request failed');
      }

      const result = await response.json();
      setCurrentJob(result);
      setServerStatus('connected');
    } catch (error) {
      console.error('Error during reconstruction:', error);
      alert(`Reconstruction failed: ${error.message}`);
    } finally {
      clearTimeout(stageTimer1);
      clearTimeout(stageTimer2);
      clearTimeout(stageTimer3);
      setIsProcessing(false);
      setActiveStage(4);
    }
  };

  const handleSelectPreset = (preset) => {
    setSelectedPreset(preset);
    setSelectedFile(null);
    setCategory(preset.category);
  };

  const handleFileChange = (file) => {
    setSelectedFile(file);
    setSelectedPreset(null);
  };

  const handleSubmit = () => {
    if (selectedFile) {
      triggerReconstruction(null, selectedFile, category);
    } else if (selectedPreset) {
      triggerReconstruction(selectedPreset.id, null, selectedPreset.category);
    }
  };

  const handleUpdateStatus = async (newStatus) => {
    if (!currentJob) return;
    try {
      const res = await fetch(`/api/v1/reconstructions/${currentJob.job_id}/status`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ approval_status: newStatus }),
      });
      if (res.ok) {
        setCurrentJob((prev) => ({ ...prev, approval_status: newStatus }));
      }
    } catch (err) {
      console.error('Status update failed:', err);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Top Navigation Bar */}
      <header className="sticky top-0 z-40 w-full border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between">
          {/* Logo & Title */}
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-blue-600 to-indigo-500 flex items-center justify-center shadow-lg shadow-blue-500/20">
              <Box className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-bold text-base tracking-tight text-white">Pixel2Mesh</span>
                <span className="px-1.5 py-0.5 text-[10px] font-mono rounded bg-blue-950 border border-blue-800 text-blue-300">
                  PyTorch Trained
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Single-Image 3D Object Reconstruction via Graph CNN
              </p>
            </div>
          </div>

          {/* Right Header Controls */}
          <div className="flex items-center gap-3">
            {/* Server Connection Pill */}
            <div className="hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-900 border border-slate-800 text-xs">
              <span
                className={`w-2 h-2 rounded-full ${
                  serverStatus === 'connected'
                    ? 'bg-emerald-400 animate-pulse'
                    : serverStatus === 'checking'
                    ? 'bg-amber-400'
                    : 'bg-red-400'
                }`}
              />
              <span className="text-slate-300 font-mono text-[11px]">
                {serverStatus === 'connected' ? 'FastAPI Model Live' : 'Backend Connecting'}
              </span>
            </div>

            {/* Method / Architecture Explainer Button */}
            <button
              onClick={() => setIsModalOpen(true)}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium text-slate-200 transition-all shadow"
            >
              <Network className="w-3.5 h-3.5 text-blue-400" />
              <span>Model Architecture</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 flex flex-col gap-5">
        {/* Model Training & Domain Notice Banner */}
        <div className="flex items-start gap-3 p-3.5 rounded-2xl bg-blue-950/30 border border-blue-800/40 text-xs text-blue-200/90 leading-relaxed">
          <Info className="w-4 h-4 text-blue-400 flex-shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold text-blue-300">Dataset & Geometry Domain: </span>
            The model is trained on ShapeNet <strong>airplane</strong> (02691156), <strong>car</strong> (02958343), and <strong>chair</strong> (03001627) for 20 epochs (best val CD: 0.000532). It performs best on clean, single centered objects on plain/white backgrounds, outputting smooth category-level geometry.
          </div>
        </div>

        {/* Responsive Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Column (7 cols): Interactive 3D Viewer & Pipeline Stepper */}
          <div className="lg:col-span-7 flex flex-col gap-4">
            <MeshViewer
              glbUrl={currentJob?.mesh?.glb_url}
              objUrl={currentJob?.mesh?.obj_url}
              vertexCount={currentJob?.mesh?.vertex_count ?? 2466}
              faceCount={currentJob?.mesh?.face_count ?? 4928}
              category={currentJob?.object_category ?? category}
            />

            <PipelineStepper activeStage={activeStage} isProcessing={isProcessing} />
          </div>

          {/* Right Column (5 cols): Upload Panel & Quality Metrics */}
          <div className="lg:col-span-5 flex flex-col gap-4">
            <UploadPanel
              presets={presets}
              selectedPreset={selectedPreset}
              onSelectPreset={handleSelectPreset}
              selectedFile={selectedFile}
              onFileChange={handleFileChange}
              category={category}
              onCategoryChange={setCategory}
              onSubmit={handleSubmit}
              isProcessing={isProcessing}
            />

            {currentJob && (
              <MetricsCard
                jobId={currentJob.job_id}
                qualityReport={currentJob.quality_report}
                meshData={currentJob.mesh}
                inferenceTimeSec={currentJob.inference_time_sec}
                isDemoMode={currentJob.is_demo_mode}
                approvalStatus={currentJob.approval_status}
                onUpdateStatus={handleUpdateStatus}
              />
            )}
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-900 bg-slate-950 py-4 text-center text-xs text-slate-400">
        Pixel2Mesh 3D Reconstruction — Single Image to Triangular Mesh (ECCV 2018)
      </footer>

      {/* Architecture Explainer Modal */}
      <ArchitectureModal isOpen={isModalOpen} onClose={() => setIsModalOpen(false)} />
    </div>
  );
}
