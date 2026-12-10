import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Box, Sparkles, Network, Layers, CheckCircle2, AlertCircle, Info } from 'lucide-react';

import MeshViewer from './components/MeshViewer';
import StudioViewer from './components/StudioViewer';
import StudioPanel from './components/StudioPanel';
import LandingPage from './components/LandingPage';
import UploadPanel from './components/UploadPanel';
import MetricsCard from './components/MetricsCard';
// import PipelineStepper from './components/PipelineStepper';
import ArchitectureModal from './components/ArchitectureModal';

export default function App() {
  const [presets, setPresets] = useState([]);
  const [selectedPreset, setSelectedPreset] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [category, setCategory] = useState('airplane');
  const [normalize, setNormalize] = useState(true);
  const [errorMessage, setErrorMessage] = useState(null);

  const [currentJob, setCurrentJob] = useState(null);
  const [selectedStage, setSelectedStage] = useState(3);
  const [isProcessing, setIsProcessing] = useState(false);
  const [activeStage, setActiveStage] = useState(4);
  const [serverStatus, setServerStatus] = useState('checking'); // 'checking', 'connected', 'offline'
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [showLanding, setShowLanding] = useState(true);
  const [viewerMode, setViewerMode] = useState('single'); // 'single' | 'studio'
  const [studioItems, setStudioItems] = useState([]);
  const [selectedStudioId, setSelectedStudioId] = useState(null);
  const [studioTemplate, setStudioTemplate] = useState('studio');
  const [savedNotice, setSavedNotice] = useState(null);
  const [hasSavedLocal, setHasSavedLocal] = useState(() => {
    try {
      return Boolean(localStorage.getItem('pixel2mesh_studio_scene_v1'));
    } catch {
      return false;
    }
  });
  const studioHistoryRef = useRef({ past: [], future: [] });
  const [historyMeta, setHistoryMeta] = useState({ canUndo: false, canRedo: false });
  const studioSeqRef = useRef(0);

  const commitStudioItems = useCallback((updater, recordHistory = true) => {
    setStudioItems((prev) => {
      const next = typeof updater === 'function' ? updater(prev) : updater;
      if (recordHistory) {
        const past = studioHistoryRef.current.past;
        past.push(prev);
        if (past.length > 30) past.shift();
        studioHistoryRef.current.future = [];
        setHistoryMeta({ canUndo: past.length > 0, canRedo: false });
      }
      return next;
    });
  }, []);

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

  const triggerReconstruction = async (presetId, file, cat, normFlag = normalize) => {
    setIsProcessing(true);
    setErrorMessage(null);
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
      formData.append('normalize', String(normFlag));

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
      setSelectedStage(3);
      setServerStatus('connected');
    } catch (error) {
      console.error('Error during reconstruction:', error);
      setErrorMessage(error.message || 'Reconstruction failed');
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
    setErrorMessage(null);
    setCategory(preset.category);
  };

  const handleFileChange = (file) => {
    setSelectedFile(file);
    setSelectedPreset(null);
    setErrorMessage(null);
    const name = (file?.name || '').toLowerCase();
    if (/(airplane|plane|jet|aircraft|boeing|airbus|fighter)/.test(name)) {
      setCategory('airplane');
    } else if (/(car|sedan|suv|coupe|truck|vehicle|audi|bmw|tesla|porsche|ford)/.test(name)) {
      setCategory('car');
    } else if (/(chair|armchair|stool|seat|sofa|recliner|bench)/.test(name)) {
      setCategory('chair');
    }
  };

  const handleSubmit = () => {
    if (selectedFile) {
      triggerReconstruction(null, selectedFile, category, normalize);
    } else if (selectedPreset) {
      triggerReconstruction(selectedPreset.id, null, selectedPreset.category, normalize);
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

  const handleAddToStudio = useCallback(() => {
    const stage3Mesh = currentJob?.mesh;
    if (!stage3Mesh || (!stage3Mesh.glb_url && !stage3Mesh.obj_url)) return;
    studioSeqRef.current += 1;
    const rawCat = currentJob?.object_category || category || 'Object';
    const prettyCat = rawCat.charAt(0).toUpperCase() + rawCat.slice(1);
    const id = `studio-${Date.now()}-${studioSeqRef.current}`;
    commitStudioItems((prev) => {
      const sameCategoryCount = prev.filter((item) => item.category === rawCat).length;
      return [
        ...prev,
        {
          id,
          category: rawCat,
          label: `${prettyCat} #${sameCategoryCount + 1}`,
          glbUrl: stage3Mesh.glb_url,
          objUrl: stage3Mesh.obj_url,
          vertexCount: stage3Mesh.vertex_count ?? 2466,
          faceCount: stage3Mesh.face_count ?? 4928,
          visible: true,
          slotIndex: prev.length,
          transform: null,
        },
      ];
    }, true);
    setSelectedStudioId(id);
  }, [currentJob, category, commitStudioItems]);

  const handleRemoveStudioItem = useCallback(
    (id) => {
      commitStudioItems((prev) => prev.filter((item) => item.id !== id), true);
      setSelectedStudioId((curr) => (curr === id ? null : curr));
    },
    [commitStudioItems]
  );

  const handleDuplicateStudioItem = useCallback(
    (id) => {
      studioSeqRef.current += 1;
      const newId = `studio-${Date.now()}-${studioSeqRef.current}`;
      commitStudioItems((prev) => {
        const src = prev.find((item) => item.id === id);
        if (!src) return prev;
        const baseCat = src.category || 'Object';
        const prettyCat = baseCat.charAt(0).toUpperCase() + baseCat.slice(1);
        const sameCategoryCount = prev.filter((item) => item.category === baseCat).length;
        const srcTransform = src.transform || {
          position: [0, 0, 0],
          rotation: [0, 0, 0],
          scale: [1, 1, 1],
        };
        const cloned = {
          ...src,
          id: newId,
          label: `${prettyCat} #${sameCategoryCount + 1}`,
          visible: true,
          slotIndex: prev.length,
          transform: {
            position: [
              srcTransform.position[0] + 0.6,
              srcTransform.position[1],
              srcTransform.position[2],
            ],
            rotation: [...srcTransform.rotation],
            scale: [...srcTransform.scale],
          },
        };
        return [...prev, cloned];
      }, true);
      setSelectedStudioId(newId);
    },
    [commitStudioItems]
  );

  const handleToggleStudioVisibility = useCallback(
    (id) => {
      commitStudioItems(
        (prev) =>
          prev.map((item) =>
            item.id === id ? { ...item, visible: item.visible === false } : item
          ),
        true
      );
    },
    [commitStudioItems]
  );

  const handleClearStudio = useCallback(() => {
    commitStudioItems([], true);
    setSelectedStudioId(null);
  }, [commitStudioItems]);

  const handleUpdateStudioTransform = useCallback(
    (id, transform, recordHistory = true) => {
      commitStudioItems(
        (prev) => prev.map((item) => (item.id === id ? { ...item, transform } : item)),
        recordHistory
      );
    },
    [commitStudioItems]
  );

  const handleSnapToGround = useCallback(
    (id) => {
      commitStudioItems(
        (prev) =>
          prev.map((item) => {
            if (item.id !== id || !item.transform) return item;
            return {
              ...item,
              transform: {
                ...item.transform,
                position: [item.transform.position[0], 0, item.transform.position[2]],
              },
            };
          }),
        true
      );
    },
    [commitStudioItems]
  );

  const handleUndoStudio = useCallback(() => {
    const past = studioHistoryRef.current.past;
    if (past.length === 0) return;
    const previous = past.pop();
    setStudioItems((current) => {
      studioHistoryRef.current.future.push(current);
      setHistoryMeta({
        canUndo: past.length > 0,
        canRedo: studioHistoryRef.current.future.length > 0,
      });
      return previous;
    });
  }, []);

  const handleRedoStudio = useCallback(() => {
    const future = studioHistoryRef.current.future;
    if (future.length === 0) return;
    const next = future.pop();
    setStudioItems((current) => {
      studioHistoryRef.current.past.push(current);
      setHistoryMeta({
        canUndo: studioHistoryRef.current.past.length > 0,
        canRedo: future.length > 0,
      });
      return next;
    });
  }, []);

  useEffect(() => {
    if (viewerMode !== 'studio') return;
    const onKeyDown = (e) => {
      const tag = e.target?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) {
          handleRedoStudio();
        } else {
          handleUndoStudio();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [viewerMode, handleUndoStudio, handleRedoStudio]);

  const showSavedToast = (msg) => {
    setSavedNotice(msg);
    setTimeout(() => setSavedNotice(null), 2200);
  };

  const handleSaveStudioLocal = useCallback(() => {
    try {
      const payload = JSON.stringify({
        version: 1,
        template: studioTemplate,
        items: studioItems,
      });
      localStorage.setItem('pixel2mesh_studio_scene_v1', payload);
      setHasSavedLocal(true);
      showSavedToast('Scene saved to browser storage.');
    } catch (err) {
      console.error('Failed to save studio scene:', err);
    }
  }, [studioTemplate, studioItems]);

  const handleLoadStudioLocal = useCallback(() => {
    try {
      const raw = localStorage.getItem('pixel2mesh_studio_scene_v1');
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed.items)) {
        if (parsed.template) setStudioTemplate(parsed.template);
        commitStudioItems(parsed.items, true);
        setSelectedStudioId(parsed.items[0]?.id ?? null);
        showSavedToast('Saved scene loaded.');
      }
    } catch (err) {
      console.error('Failed to load studio scene:', err);
    }
  }, [commitStudioItems]);

  const handleExportStudioJson = useCallback(() => {
    const payload = JSON.stringify(
      { version: 1, template: studioTemplate, items: studioItems },
      null,
      2
    );
    const blob = new Blob([payload], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `pixel2mesh-studio-scene-${Date.now()}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, [studioTemplate, studioItems]);

  const handleImportStudioJson = useCallback(
    (file) => {
      const reader = new FileReader();
      reader.onload = (e) => {
        try {
          const parsed = JSON.parse(e.target?.result || '{}');
          if (Array.isArray(parsed.items)) {
            if (parsed.template) setStudioTemplate(parsed.template);
            commitStudioItems(parsed.items, true);
            setSelectedStudioId(parsed.items[0]?.id ?? null);
            showSavedToast(`Loaded ${parsed.items.length} object(s) from JSON.`);
          }
        } catch (err) {
          console.error('Invalid studio scene JSON:', err);
        }
      };
      reader.readAsText(file);
    },
    [commitStudioItems]
  );

  if (showLanding) {
    return (
      <LandingPage
        serverStatus={serverStatus}
        onStartModeling={() => {
          setViewerMode('single');
          setShowLanding(false);
        }}
        onOpenStudio={() => {
          setViewerMode('studio');
          setShowLanding(false);
        }}
      />
    );
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Top Navigation Bar */}
      <header className="sticky top-0 z-40 w-full border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between">
          {/* Logo & Title */}
          <button
            type="button"
            onClick={() => setShowLanding(true)}
            className="flex items-center gap-3 text-left rounded-xl focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
            title="Back to landing page"
          >
            <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-blue-600 to-indigo-500 flex items-center justify-center shadow-lg shadow-blue-500/20">
              <Box className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-bold text-base tracking-tight text-white">Pixel2Mesh</span>
              </div>
              <p className="text-[11px] text-slate-400">
                Single-Image 3D Object Reconstruction via Graph CNN
              </p>
            </div>
          </button>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 flex flex-col gap-5">
        {/* Model Training & Domain Notice Banner */}
        {/* <div className="flex items-start gap-3 p-3.5 rounded-2xl bg-blue-950/30 border border-blue-800/40 text-xs text-blue-200/90 leading-relaxed">
          <Info className="w-4 h-4 text-blue-400 flex-shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold text-blue-300">Dataset & Geometry Domain: </span>
            The model is trained on ShapeNet <strong>airplane</strong> (02691156), <strong>car</strong> (02958343), and <strong>chair</strong> (03001627) for 20 epochs (best val CD: 0.000532). It performs best on clean, single centered objects on plain/white backgrounds, outputting smooth category-level geometry.
          </div>
        </div> */}

        {/* Responsive Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Column (7 cols): Viewer Mode Tabs + Progressive 3D Viewer / Studio */}
          <div className="lg:col-span-7 flex flex-col gap-4">
            {/* Viewer Mode Toggle: Single Mesh vs Studio */}
            <div className="flex items-center justify-between gap-3 p-2.5 rounded-2xl bg-slate-900/70 border border-slate-800 backdrop-blur-sm">
              <div
                role="tablist"
                aria-label="Viewer mode"
                className="inline-flex items-center p-1 rounded-xl bg-slate-950 border border-slate-800"
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={viewerMode === 'single'}
                  onClick={() => setViewerMode('single')}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all flex items-center gap-1.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
                    viewerMode === 'single'
                      ? 'bg-blue-600 text-white shadow-md'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/70'
                  }`}
                >
                  <Box className="w-3.5 h-3.5" />
                  <span>Single Mesh</span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={viewerMode === 'studio'}
                  onClick={() => setViewerMode('studio')}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all flex items-center gap-1.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
                    viewerMode === 'studio'
                      ? 'bg-indigo-600 text-white shadow-md'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/70'
                  }`}
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>Studio</span>
                  <span
                    className={`text-[10px] font-mono px-1.5 py-0.5 rounded ${
                      viewerMode === 'studio'
                        ? 'bg-indigo-700/80 text-indigo-100'
                        : 'bg-slate-900 text-slate-400'
                    }`}
                  >
                    {studioItems.length}
                  </span>
                </button>
              </div>
              <span className="text-[11px] text-slate-400 hidden sm:inline pr-1">
                {viewerMode === 'studio'
                  ? 'Click object to edit · Drag to orbit'
                  : 'Inspect progressive mesh stages'}
              </span>
            </div>

            {viewerMode === 'studio' ? (
              <div className="flex flex-col gap-4">
                <StudioViewer
                  items={studioItems}
                  selectedId={selectedStudioId}
                  onSelect={setSelectedStudioId}
                  template={studioTemplate}
                  onTemplateChange={setStudioTemplate}
                  onRemoveItem={handleRemoveStudioItem}
                  onDuplicateItem={handleDuplicateStudioItem}
                  onClearAll={handleClearStudio}
                  onUpdateItemTransform={handleUpdateStudioTransform}
                  canUndo={historyMeta.canUndo}
                  canRedo={historyMeta.canRedo}
                  onUndo={handleUndoStudio}
                  onRedo={handleRedoStudio}
                />
                <StudioPanel
                  items={studioItems}
                  selectedId={selectedStudioId}
                  onSelect={setSelectedStudioId}
                  onToggleVisibility={handleToggleStudioVisibility}
                  onDuplicate={handleDuplicateStudioItem}
                  onDelete={handleRemoveStudioItem}
                  onAddCurrent={handleAddToStudio}
                  canAddCurrent={Boolean(
                    currentJob?.mesh?.glb_url || currentJob?.mesh?.obj_url
                  )}
                  onUpdateTransform={handleUpdateStudioTransform}
                  onSnapToGround={handleSnapToGround}
                  onSaveLocal={handleSaveStudioLocal}
                  onLoadLocal={handleLoadStudioLocal}
                  hasSavedLocal={hasSavedLocal}
                  savedNotice={savedNotice}
                  onExportJson={handleExportStudioJson}
                  onImportJson={handleImportStudioJson}
                />
              </div>
            ) : (() => {
              const stageMeshes = currentJob?.stage_meshes || [
                { stage: 1, name: 'Stage 1 · Coarse', vertex_count: 156, face_count: 308 },
                { stage: 2, name: 'Stage 2 · Unpooled', vertex_count: 618, face_count: 1232 },
                { stage: 3, name: 'Stage 3 · Fine', vertex_count: 2466, face_count: 4928 },
              ];
              const activeStageMesh =
                stageMeshes.find((m) => m.stage === selectedStage) || currentJob?.mesh;
              const inputImageUrl = currentJob?.source_image_url || currentJob?.model_input_url;

              return (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-3 p-3 rounded-2xl bg-slate-900/70 border border-slate-800 backdrop-blur-sm">
                    <div className="flex items-center gap-2">
                      <Layers className="w-4 h-4 text-blue-400" />
                      <span className="text-xs font-semibold text-slate-200 uppercase tracking-wider">
                        Progressive Mesh Stage
                      </span>
                    </div>
                    <div
                      role="tablist"
                      aria-label="Progressive mesh stage selector"
                      className="inline-flex items-center p-1 rounded-xl bg-slate-950 border border-slate-800"
                    >
                      {stageMeshes.map((stageItem) => {
                        const isActive = selectedStage === stageItem.stage;
                        return (
                          <button
                            key={stageItem.stage}
                            type="button"
                            role="tab"
                            aria-selected={isActive}
                            onClick={() => setSelectedStage(stageItem.stage)}
                            disabled={!currentJob?.stage_meshes && stageItem.stage !== 3}
                            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all flex items-center gap-1.5 ${
                              isActive
                                ? 'bg-blue-600 text-white shadow-md'
                                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/70'
                            } disabled:opacity-40 disabled:cursor-not-allowed`}
                          >
                            <span>Stage {stageItem.stage}</span>
                            <span
                              className={`text-[10px] font-mono px-1.5 py-0.5 rounded ${
                                isActive ? 'bg-blue-700/80 text-blue-100' : 'bg-slate-900 text-slate-400'
                              }`}
                            >
                              {stageItem.vertex_count.toLocaleString()}v
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Side-by-Side Original Input Image & 3D Viewer */}
                  <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-stretch">
                    <div className="md:col-span-4 rounded-2xl bg-slate-900/70 border border-slate-800 p-4 flex flex-col justify-between gap-3">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
                          Input Image
                        </span>
                        <span className="text-[11px] font-mono text-slate-400">
                          {(currentJob?.object_category ?? category).toUpperCase()}
                        </span>
                      </div>

                      <div className="flex-1 flex items-center justify-center rounded-xl bg-slate-950/90 border border-slate-800 overflow-hidden min-h-[200px]">
                        {inputImageUrl ? (
                          <img
                            src={inputImageUrl}
                            alt="Original input"
                            className="w-full h-full max-h-[380px] object-contain p-2"
                          />
                        ) : (
                          <span className="text-xs text-slate-500">No input image loaded</span>
                        )}
                      </div>

                      <div className="text-[11px] text-slate-400 flex items-center justify-between border-t border-slate-800/80 pt-2.5">
                        <span>Selected Output</span>
                        <span className="font-mono text-slate-200">
                          {(activeStageMesh?.vertex_count ?? 2466).toLocaleString()} verts /{' '}
                          {(activeStageMesh?.face_count ?? 4928).toLocaleString()} faces
                        </span>
                      </div>
                    </div>

                    <div className="md:col-span-8">
                      <MeshViewer
                        glbUrl={activeStageMesh?.glb_url ?? currentJob?.mesh?.glb_url}
                        objUrl={activeStageMesh?.obj_url ?? currentJob?.mesh?.obj_url}
                        referenceGlbUrl={currentJob?.mesh?.glb_url}
                        referenceObjUrl={currentJob?.mesh?.obj_url}
                        vertexCount={activeStageMesh?.vertex_count ?? currentJob?.mesh?.vertex_count ?? 2466}
                        faceCount={activeStageMesh?.face_count ?? currentJob?.mesh?.face_count ?? 4928}
                        category={currentJob?.object_category ?? category}
                        stageLabel={`STAGE ${selectedStage}`}
                      />
                    </div>
                  </div>
                </>
              );
            })()}

            {/* Model Input Preview & Auto-Framing Status */}
            {currentJob?.model_input_url && (
              <div className="p-4 rounded-2xl bg-slate-900/60 border border-slate-800 backdrop-blur-sm flex flex-col gap-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
                    Model Input Comparison
                  </span>
                  {currentJob.normalization && !currentJob.normalization.applied && (
                    <span className="text-[11px] text-slate-400 font-mono">
                      Auto-framing skipped: {currentJob.normalization.reason || 'disabled'}
                    </span>
                  )}
                  {currentJob.normalization?.applied && (
                    <span className="text-[11px] text-emerald-400 font-mono">
                      Auto-framed (scale {currentJob.normalization.scale?.toFixed(2)}x)
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-start gap-4">
                  {currentJob.normalization?.applied && currentJob.source_image_url && (
                    <div className="flex flex-col gap-1.5">
                      <span className="text-[11px] text-slate-400">Your photo</span>
                      <img
                        src={currentJob.source_image_url}
                        alt="Your photo"
                        className="w-28 h-28 object-contain rounded-xl border border-slate-700 bg-slate-950"
                      />
                    </div>
                  )}
                  <div className="flex flex-col gap-1.5">
                    <span className="text-[11px] text-slate-400">Model input (224x224)</span>
                    <img
                      src={currentJob.model_input_url}
                      alt="Model input 224x224"
                      className="w-28 h-28 object-contain rounded-xl border border-slate-700 bg-white"
                    />
                  </div>
                </div>

                {currentJob.normalization?.warnings?.length > 0 && (
                  <div className="flex items-start gap-2 p-2.5 rounded-xl bg-amber-950/40 border border-amber-500/40 text-xs text-amber-200">
                    <AlertCircle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
                    <span>{currentJob.normalization.warnings.join(' ')}</span>
                  </div>
                )}
              </div>
            )}

            {/* <PipelineStepper activeStage={activeStage} isProcessing={isProcessing} /> */}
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
              normalize={normalize}
              onNormalizeChange={setNormalize}
              errorMessage={errorMessage}
              onSubmit={handleSubmit}
              isProcessing={isProcessing}
            />

            {currentJob && (
              <MetricsCard
                jobId={currentJob.job_id}
                qualityReport={currentJob.quality_report}
                meshData={currentJob.mesh}
                inferenceTimeSec={currentJob.inference_time_sec}
                totalProcessingTimeSec={currentJob.total_processing_time_sec}
                isDemoMode={currentJob.is_demo_mode}
                approvalStatus={currentJob.approval_status}
                onUpdateStatus={handleUpdateStatus}
                onAddToStudio={handleAddToStudio}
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
