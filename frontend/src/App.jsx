import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Box, Sparkles, Network, Layers, CheckCircle2, AlertCircle, Info } from 'lucide-react';

import MeshViewer from './components/MeshViewer';
import StudioViewer from './components/StudioViewer';
import StudioPanel from './components/StudioPanel';
import StudioWorkspace from './components/StudioWorkspace';
import LandingPage from './components/LandingPage';
import UploadPanel from './components/UploadPanel';
import MetricsCard from './components/MetricsCard';
// import PipelineStepper from './components/PipelineStepper';
import ArchitectureModal from './components/ArchitectureModal';
import PanelHeader from './components/ui/PanelHeader';
import SegmentedControl from './components/ui/SegmentedControl';
import StatRow from './components/ui/StatRow';
import { useSmoothValue } from './hooks/useMeshMorph';

export default function App() {
  const [presets, setPresets] = useState([]);
  const [selectedPreset, setSelectedPreset] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [category, setCategory] = useState('airplane');
  const [normalize, setNormalize] = useState(true);
  const [errorMessage, setErrorMessage] = useState(null);

  const [currentJob, setCurrentJob] = useState(null);
  const [selectedStage, setSelectedStage] = useState(3);
  const [stageTarget, setStageTarget] = useState(3);
  const [isScrubbingStage, setIsScrubbingStage] = useState(false);
  const smoothedStage = useSmoothValue(stageTarget, 280);
  const stageProgress = isScrubbingStage ? stageTarget : smoothedStage;
  const [showInputComparison, setShowInputComparison] = useState(false);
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
      setStageTarget(3);
      setIsScrubbingStage(false);
      setServerStatus('connected');
      return result;
    } catch (error) {
      console.error('Error during reconstruction:', error);
      setErrorMessage(error.message || 'Reconstruction failed');
      return null;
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

  const handleAddJobToStudio = useCallback(
    (jobResult, fallbackCat) => {
      const stage3Mesh = jobResult?.mesh;
      if (!stage3Mesh || (!stage3Mesh.glb_url && !stage3Mesh.obj_url)) return null;
      studioSeqRef.current += 1;
      const rawCat = jobResult?.object_category || fallbackCat || category || 'Object';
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
      return id;
    },
    [category, commitStudioItems]
  );

  const handleAddImportedMesh = useCallback(
    ({ name, glbUrl, objUrl }) => {
      studioSeqRef.current += 1;
      const baseName = (name || 'Imported Mesh').replace(/\.(glb|gltf|obj)$/i, '').trim() || 'Imported Mesh';
      const id = `studio-import-${Date.now()}-${studioSeqRef.current}`;
      commitStudioItems((prev) => {
        const existingLabels = new Set(prev.map((i) => i.label));
        let label = baseName;
        let idx = 2;
        while (existingLabels.has(label)) {
          label = `${baseName} (${idx})`;
          idx += 1;
        }
        return [
          ...prev,
          {
            id,
            category: 'imported',
            label,
            glbUrl: glbUrl || null,
            objUrl: objUrl || null,
            vertexCount: 0,
            faceCount: 0,
            visible: true,
            slotIndex: prev.length,
            targetSize: 2.0,
            centerAtOrigin: true,
            transform: null,
          },
        ];
      }, true);
      setSelectedStudioId(id);
      return id;
    },
    [commitStudioItems]
  );

  const handleUpdateStudioStats = useCallback(
    (id, stats) => {
      setStudioItems((prev) =>
        prev.map((item) => (item.id === id ? { ...item, ...stats } : item))
      );
    },
    []
  );

  const handleAddToStudio = useCallback(() => {
    handleAddJobToStudio(currentJob, category);
  }, [currentJob, category, handleAddJobToStudio]);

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
        const clonedEdits = src.meshEdits
          ? Object.fromEntries(
              Object.entries(src.meshEdits).map(([k, v]) => [
                k,
                v instanceof Float32Array ? new Float32Array(v) : new Float32Array(v),
              ])
            )
          : null;
        const cloned = {
          ...src,
          id: newId,
          label: `${prettyCat} #${sameCategoryCount + 1}`,
          visible: true,
          slotIndex: prev.length,
          meshEdits: clonedEdits,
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

  const handleUpdateMeshEdits = useCallback(
    (id, meshKey, positions, recordHistory = true) => {
      commitStudioItems(
        (prev) =>
          prev.map((item) =>
            item.id === id
              ? {
                  ...item,
                  meshEdits: { ...(item.meshEdits || {}), [meshKey]: positions },
                }
              : item
          ),
        recordHistory
      );
    },
    [commitStudioItems]
  );

  const handleResetMeshEdits = useCallback(
    (id) => {
      commitStudioItems(
        (prev) =>
          prev.map((item) => (item.id === id ? { ...item, meshEdits: null } : item)),
        true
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

  const showSavedToast = (msg) => {
    setSavedNotice(msg);
    setTimeout(() => setSavedNotice(null), 2200);
  };

  const serializeStudioItems = (itemsList) =>
    itemsList.map((item) =>
      item.meshEdits
        ? {
            ...item,
            meshEdits: Object.fromEntries(
              Object.entries(item.meshEdits).map(([k, v]) => [k, Array.from(v)])
            ),
          }
        : item
    );

  const deserializeStudioItems = (itemsList) =>
    itemsList.map((item) =>
      item.meshEdits
        ? {
            ...item,
            meshEdits: Object.fromEntries(
              Object.entries(item.meshEdits).map(([k, v]) => [k, new Float32Array(v)])
            ),
          }
        : item
    );

  const handleSaveStudioLocal = useCallback(() => {
    try {
      const payload = JSON.stringify({
        version: 1,
        template: studioTemplate,
        items: serializeStudioItems(studioItems),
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
        const hydrated = deserializeStudioItems(parsed.items);
        commitStudioItems(hydrated, true);
        setSelectedStudioId(hydrated[0]?.id ?? null);
        showSavedToast('Saved scene loaded.');
      }
    } catch (err) {
      console.error('Failed to load studio scene:', err);
    }
  }, [commitStudioItems]);

  const handleExportStudioJson = useCallback(() => {
    const payload = JSON.stringify(
      { version: 1, template: studioTemplate, items: serializeStudioItems(studioItems) },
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
            const hydrated = deserializeStudioItems(parsed.items);
            commitStudioItems(hydrated, true);
            setSelectedStudioId(hydrated[0]?.id ?? null);
            showSavedToast(`Loaded ${hydrated.length} object(s) from JSON.`);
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

  if (viewerMode === 'studio') {
    return (
      <StudioWorkspace
        viewerMode={viewerMode}
        onViewerModeChange={setViewerMode}
        onGoLanding={() => setShowLanding(true)}
        items={studioItems}
        selectedId={selectedStudioId}
        onSelect={setSelectedStudioId}
        template={studioTemplate}
        onTemplateChange={setStudioTemplate}
        onRemoveItem={handleRemoveStudioItem}
        onDuplicateItem={handleDuplicateStudioItem}
        onClearAll={handleClearStudio}
        onUpdateTransform={handleUpdateStudioTransform}
        onToggleVisibility={handleToggleStudioVisibility}
        onAddCurrent={handleAddToStudio}
        canAddCurrent={Boolean(currentJob?.mesh?.glb_url || currentJob?.mesh?.obj_url)}
        onSnapToGround={handleSnapToGround}
        onSaveLocal={handleSaveStudioLocal}
        onLoadLocal={handleLoadStudioLocal}
        hasSavedLocal={hasSavedLocal}
        savedNotice={savedNotice}
        onExportJson={handleExportStudioJson}
        onImportJson={handleImportStudioJson}
        canUndo={historyMeta.canUndo}
        canRedo={historyMeta.canRedo}
        onUndo={handleUndoStudio}
        onRedo={handleRedoStudio}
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
        isProcessing={isProcessing}
        onTriggerReconstruction={triggerReconstruction}
        onAddJobToStudio={handleAddJobToStudio}
        onAddImportedMesh={handleAddImportedMesh}
        onUpdateItemStats={handleUpdateStudioStats}
        onUpdateMeshEdits={handleUpdateMeshEdits}
        onResetMeshEdits={handleResetMeshEdits}
      />
    );
  }

  return (
    <div className="h-screen w-screen overflow-hidden bg-[var(--bg-panel)] text-[var(--text)] flex flex-col">
      {/* Slim Top Navigation Bar (matches Studio top bar) */}
      <header className="h-8 px-2 bg-[var(--bg-panel)] border-b border-[var(--border)] flex items-center justify-between gap-2 flex-shrink-0 z-40">
        <div className="flex items-center gap-2 min-w-0">
          <button
            type="button"
            onClick={() => setShowLanding(true)}
            className="flex items-center gap-1.5 px-1.5 h-6 rounded-[var(--radius)] hover:bg-[var(--bg-hover)] text-[var(--text)] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[var(--accent)]"
            title="Back to landing page"
          >
            <Box className="w-3.5 h-3.5 text-[var(--accent)]" />
            <span className="font-semibold text-[12px] tracking-tight text-white">
              Pixel2Mesh
            </span>
          </button>

          <div className="w-px h-4 bg-[var(--border)]" aria-hidden="true" />

          <SegmentedControl
            ariaLabel="Viewer mode"
            value={viewerMode}
            onChange={setViewerMode}
            options={[
              { id: 'single', label: 'Single Mesh', icon: Box },
              { id: 'studio', label: 'Studio', icon: Sparkles, badge: studioItems.length },
            ]}
          />
        </div>

        <span className="text-[11px] text-[var(--text-muted)] hidden sm:inline pr-1">
          Inspect progressive mesh stages
        </span>
      </header>

      {/* Main Content Area (fills 100vh minus header & status bar) */}
      <main className="flex-1 min-h-0 p-2.5 flex flex-col lg:flex-row gap-2.5 overflow-hidden">
        {/* Left Column: Stage selector + Input Image (180px) + 3D Viewport + Collapsible Comparison */}
        <div className="flex-1 min-w-0 min-h-0 flex flex-col gap-2.5">
          {(() => {
            const stageMeshes = currentJob?.stage_meshes || [
              { stage: 1, name: 'Stage 1 · Coarse', vertex_count: 156, face_count: 308 },
              { stage: 2, name: 'Stage 2 · Unpooled', vertex_count: 618, face_count: 1232 },
              { stage: 3, name: 'Stage 3 · Fine', vertex_count: 2466, face_count: 4928 },
            ];
            const displayStage = Math.max(
              1,
              Math.min(3, Math.ceil(stageProgress - 0.001) || selectedStage)
            );
            const activeStageMesh =
              stageMeshes.find((m) => m.stage === displayStage) ||
              stageMeshes.find((m) => m.stage === selectedStage) ||
              currentJob?.mesh;
            const inputImageUrl = currentJob?.source_image_url || currentJob?.model_input_url;

            return (
              <>
                <div className="bg-[var(--bg-panel)] border border-[var(--border)] rounded-[var(--radius)] overflow-hidden flex-shrink-0">
                  <PanelHeader
                    title="Progressive mesh stage"
                    icon={Layers}
                    right={
                      <div className="flex items-center gap-2">
                        <SegmentedControl
                          ariaLabel="Progressive mesh stage selector"
                          value={selectedStage}
                          onChange={(stg) => {
                            setIsScrubbingStage(false);
                            setSelectedStage(stg);
                            setStageTarget(stg);
                          }}
                          options={stageMeshes.map((stageItem) => ({
                            id: stageItem.stage,
                            label: `Stage ${stageItem.stage}`,
                            badge: `${stageItem.vertex_count.toLocaleString()}v`,
                            disabled: !currentJob?.stage_meshes && stageItem.stage !== 3,
                          }))}
                        />
                        <div className="hidden sm:flex items-center gap-1.5 pl-1 border-l border-[var(--border)]">
                          <input
                            type="range"
                            min={1}
                            max={3}
                            step={0.01}
                            value={stageProgress}
                            disabled={!currentJob?.stage_meshes}
                            onChange={(e) => {
                              const val = parseFloat(e.target.value);
                              setIsScrubbingStage(true);
                              setStageTarget(val);
                              setSelectedStage(Math.round(val));
                            }}
                            aria-label="Scrub between mesh stages"
                            title="Scrub between Stage 1, 2, and 3"
                            className="w-24 accent-[var(--accent)] cursor-pointer disabled:opacity-40"
                          />
                          <span className="font-mono text-[10px] text-[var(--text-muted)] w-6 tabular-nums">
                            {stageProgress.toFixed(1)}
                          </span>
                        </div>
                      </div>
                    }
                  />
                </div>

                {/* Side-by-Side Compact Input Image (180px) & Full-Height 3D Viewer */}
                <div className="flex-1 min-h-0 flex flex-col md:flex-row gap-2.5">
                  <div className="w-full md:w-[180px] flex-shrink-0 rounded-[var(--radius)] bg-[var(--bg-panel)] border border-[var(--border)] flex flex-col overflow-hidden">
                    <PanelHeader
                      title="Input image"
                      right={
                        <span className="text-[10px] font-mono text-[var(--text-muted)] capitalize">
                          {currentJob?.object_category ?? category}
                        </span>
                      }
                    />

                    <div className="flex-1 flex items-center justify-center bg-[var(--bg-input)] border-b border-[var(--border)] overflow-hidden min-h-[120px] p-2">
                      {inputImageUrl ? (
                        <img
                          src={inputImageUrl}
                          alt="Original input"
                          className="w-full h-full object-contain"
                        />
                      ) : (
                        <span className="text-[11px] text-[var(--text-muted)]">
                          No image
                        </span>
                      )}
                    </div>

                    <StatRow
                      label="Output"
                      value={`${(activeStageMesh?.vertex_count ?? 2466).toLocaleString()}v`}
                    />
                  </div>

                  <div className="flex-1 min-w-0 min-h-0">
                    <MeshViewer
                      glbUrl={activeStageMesh?.glb_url ?? currentJob?.mesh?.glb_url}
                      objUrl={activeStageMesh?.obj_url ?? currentJob?.mesh?.obj_url}
                      referenceGlbUrl={currentJob?.mesh?.glb_url}
                      referenceObjUrl={currentJob?.mesh?.obj_url}
                      vertexCount={activeStageMesh?.vertex_count ?? currentJob?.mesh?.vertex_count ?? 2466}
                      faceCount={activeStageMesh?.face_count ?? currentJob?.mesh?.face_count ?? 4928}
                      category={currentJob?.object_category ?? category}
                      stageLabel={`Stage ${displayStage}`}
                      stageProgress={stageProgress}
                      stageMeshes={currentJob?.stage_meshes || null}
                    />
                  </div>
                </div>
              </>
            );
          })()}

          {/* Collapsible Model Input Comparison (collapsed by default) */}
          {currentJob?.model_input_url && (
            <div className="rounded-[var(--radius)] bg-[var(--bg-panel)] border border-[var(--border)] overflow-hidden flex flex-col flex-shrink-0">
              <PanelHeader
                title="Model input comparison"
                collapsible
                isOpen={showInputComparison}
                onToggle={() => setShowInputComparison((v) => !v)}
                right={
                  <>
                    {currentJob.normalization && !currentJob.normalization.applied && (
                      <span className="text-[11px] text-[var(--text-muted)] font-mono">
                        Auto-framing skipped: {currentJob.normalization.reason || 'disabled'}
                      </span>
                    )}
                    {currentJob.normalization?.applied && (
                      <span className="text-[11px] text-[#88c043] font-mono">
                        Auto-framed (scale {currentJob.normalization.scale?.toFixed(2)}x)
                      </span>
                    )}
                  </>
                }
              />

              {showInputComparison && (
                <div className="p-2.5 flex flex-col gap-2">
                  <div className="flex flex-wrap items-start gap-3">
                    {currentJob.normalization?.applied && currentJob.source_image_url && (
                      <div className="flex flex-col gap-1">
                        <span className="text-[11px] text-[var(--text-muted)]">Your photo</span>
                        <img
                          src={currentJob.source_image_url}
                          alt="Your photo"
                          className="w-20 h-20 object-contain rounded-[var(--radius)] border border-[var(--border)] bg-[var(--bg-input)]"
                        />
                      </div>
                    )}
                    <div className="flex flex-col gap-1">
                      <span className="text-[11px] text-[var(--text-muted)]">
                        Model input (224x224)
                      </span>
                      <img
                        src={currentJob.model_input_url}
                        alt="Model input 224x224"
                        className="w-20 h-20 object-contain rounded-[var(--radius)] border border-[var(--border)] bg-white"
                      />
                    </div>
                  </div>

                  {currentJob.normalization?.warnings?.length > 0 && (
                    <div className="flex items-start gap-2 p-2 rounded-[var(--radius)] bg-[#3d331e] border border-[#b48a2e] text-[11px] text-[#f5d58c]">
                      <AlertCircle className="w-3.5 h-3.5 text-[#f5d58c] flex-shrink-0 mt-0.5" />
                      <span>{currentJob.normalization.warnings.join(' ')}</span>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right Column: Upload Panel & Quality Metrics */}
        <div className="w-full lg:w-[400px] xl:w-[430px] flex-shrink-0 min-h-0 overflow-y-auto flex flex-col gap-2.5">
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
      </main>

      {/* Bottom 24px Status Bar (with pinned footer text) */}
      <footer className="h-6 px-2.5 border-t border-[var(--border)] bg-[var(--bg-panel)] flex items-center justify-between text-[11px] text-[var(--text-muted)] flex-shrink-0">
        <span>Pixel2Mesh 3D Reconstruction — Single Image to Triangular Mesh (ECCV 2018)</span>
        <span className="hidden sm:inline font-mono text-[10px]">
          W Wireframe · R Reset Camera
        </span>
      </footer>

      {/* Architecture Explainer Modal */}
      <ArchitectureModal isOpen={isModalOpen} onClose={() => setIsModalOpen(false)} />
    </div>
  );
}
