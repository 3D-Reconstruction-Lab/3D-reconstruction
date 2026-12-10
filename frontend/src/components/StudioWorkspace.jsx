import React, { useState, useRef, useEffect } from 'react';
import {
  Box,
  MousePointer,
  Move,
  RotateCw,
  Maximize2,
  Sparkles,
  X,
  Magnet,
  RotateCcw,
} from 'lucide-react';
import StudioViewer from './StudioViewer';
import CraneLogo from './CraneLogo';
import StudioPanel from './StudioPanel';
import UploadPanel from './UploadPanel';
import SegmentedControl from './ui/SegmentedControl';
import IconButton from './ui/IconButton';
import PanelHeader from './ui/PanelHeader';

export default function StudioWorkspace({
  viewerMode,
  onViewerModeChange,
  onGoLanding,
  // Studio state & handlers from App.jsx
  items,
  selectedId,
  onSelect,
  template,
  onTemplateChange,
  onRemoveItem,
  onDuplicateItem,
  onClearAll,
  onUpdateTransform,
  onToggleVisibility,
  onAddCurrent,
  canAddCurrent,
  onSnapToGround,
  onSaveLocal,
  onLoadLocal,
  hasSavedLocal,
  savedNotice,
  onExportJson,
  onImportJson,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  // Reconstruction props for Add modals
  presets = [],
  selectedPreset,
  onSelectPreset,
  selectedFile,
  onFileChange,
  category,
  onCategoryChange,
  normalize,
  onNormalizeChange,
  errorMessage,
  isProcessing,
  onTriggerReconstruction,
  onAddJobToStudio,
  onAddImportedMesh,
  onUpdateItemStats,
  onUpdateMeshEdits,
  onResetMeshEdits,
}) {
  const viewerRef = useRef(null);
  const menuBarRef = useRef(null);
  const sceneJsonInputRef = useRef(null);
  const meshImportInputRef = useRef(null);

  const [studioMode, setStudioMode] = useState('object'); // 'object' | 'edit'
  const [toolMode, setToolMode] = useState('translate'); // 'select' | 'translate' | 'rotate' | 'scale' | 'soft'
  const [shadingMode, setShadingMode] = useState('clay'); // 'wireframe' | 'clay' | 'shaded'
  const [wireframeOverlay, setWireframeOverlay] = useState(false);
  const [showGrid, setShowGrid] = useState(true);
  const [showAxes, setShowAxes] = useState(true);
  const [groundSnap, setGroundSnap] = useState(true);
  const [gridSnap, setGridSnap] = useState(false);
  const [turntable, setTurntable] = useState(false);

  // Phase 5: Soft-selection Edit Mode state
  const [softFalloff, setSoftFalloff] = useState('smooth'); // 'smooth' | 'linear' | 'sharp'
  const [softRadius, setSoftRadius] = useState(0.35);
  const [softConnectedOnly, setSoftConnectedOnly] = useState(false);

  const [openMenu, setOpenMenu] = useState(null); // 'file' | 'edit' | 'add' | 'render' | null
  const [addModal, setAddModal] = useState(null); // 'gallery' | 'photo' | null
  const [modalMetrics, setModalMetrics] = useState(null);
  const [toast, setToast] = useState(null);
  const [isDraggingFile, setIsDraggingFile] = useState(false);

  const showToast = (message, kind = 'info') => {
    setToast({ message, kind });
    setTimeout(() => {
      setToast((curr) => (curr?.message === message ? null : curr));
    }, 3500);
  };

  const MAX_IMPORT_BYTES = 50 * 1024 * 1024;

  const handleImportMeshFile = (file) => {
    if (!file) return;
    const name = file.name || '';
    const extMatch = name.match(/\.(glb|gltf|obj)$/i);
    if (!extMatch) {
      showToast('Unsupported file', 'error');
      return;
    }
    if (file.size > MAX_IMPORT_BYTES) {
      showToast('File too large', 'error');
      return;
    }
    const ext = extMatch[1].toLowerCase();
    const blobUrl = URL.createObjectURL(file);
    onAddImportedMesh?.({
      name,
      glbUrl: ext === 'obj' ? null : blobUrl,
      objUrl: ext === 'obj' ? blobUrl : null,
    });
    showToast(`Imported ${name}`, 'success');
  };

  // Keyboard shortcuts (ignored while typing in inputs or when a modal is open)
  useEffect(() => {
    const onKeyDown = (e) => {
      if (addModal) return;
      const tag = e.target?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || e.target?.isContentEditable) {
        return;
      }

      const key = e.key.toLowerCase();
      const mod = e.metaKey || e.ctrlKey;

      if (mod && key === 'z') {
        e.preventDefault();
        if (e.shiftKey) {
          onRedo?.();
        } else {
          onUndo?.();
        }
        return;
      }

      if (mod) return;

      if (key === 'tab') {
        e.preventDefault();
        setStudioMode((m) => (m === 'object' ? 'edit' : 'object'));
      } else if (key === 'g') {
        setStudioMode('object');
        setToolMode('translate');
      } else if (key === 'r') {
        setStudioMode('object');
        setToolMode('rotate');
      } else if (key === 's') {
        setStudioMode('object');
        setToolMode('scale');
      } else if (key === 'x' || e.key === 'Delete') {
        if (selectedId) onRemoveItem?.(selectedId);
      } else if (e.shiftKey && key === 'd') {
        e.preventDefault();
        if (selectedId) onDuplicateItem?.(selectedId);
      } else if (key === 'z') {
        setShadingMode((curr) =>
          curr === 'wireframe' ? 'clay' : curr === 'clay' ? 'shaded' : 'wireframe'
        );
      } else if (key === 'f') {
        viewerRef.current?.frameSelected();
      } else if (e.key === 'Home') {
        e.preventDefault();
        viewerRef.current?.frameAll();
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [addModal, selectedId, onRemoveItem, onDuplicateItem, onUndo, onRedo]);

  // Close menus on outside click or Escape
  useEffect(() => {
    if (!openMenu) return;
    const handlePointerDown = (e) => {
      if (menuBarRef.current && !menuBarRef.current.contains(e.target)) {
        setOpenMenu(null);
      }
    };
    const handleKey = (e) => {
      if (e.key === 'Escape') setOpenMenu(null);
    };
    window.addEventListener('pointerdown', handlePointerDown);
    window.addEventListener('keydown', handleKey);
    return () => {
      window.removeEventListener('pointerdown', handlePointerDown);
      window.removeEventListener('keydown', handleKey);
    };
  }, [openMenu]);

  const handleDemoGallerySelect = async (preset) => {
    if (isProcessing) return;
    onSelectPreset?.(preset);
    const result = await onTriggerReconstruction?.(preset.id, null, preset.category, normalize);
    if (result) {
      onAddJobToStudio?.(result, preset.category);
      setAddModal(null);
      const cd = result.quality_report?.chamfer_distance;
      const lat = result.inference_time_sec;
      const parts = [`Added ${preset.name}`];
      if (lat != null) parts.push(`${lat.toFixed(2)}s`);
      if (cd != null) parts.push(`CD: ${cd.toFixed(5)}`);
      showToast(parts.join(' · '), 'success');
    }
  };

  const handlePhotoReconstruct = async () => {
    if (isProcessing || !selectedFile) return;
    setModalMetrics(null);
    const result = await onTriggerReconstruction?.(null, selectedFile, category, normalize);
    if (result) {
      onAddJobToStudio?.(result, category);
      const cd = result.quality_report?.chamfer_distance;
      const lat = result.inference_time_sec;
      setModalMetrics({
        latency: lat,
        total: result.total_processing_time_sec,
        chamfer: cd,
        category: result.object_category || category,
      });
      const parts = [`Added ${result.object_category || category} to scene`];
      if (lat != null) parts.push(`${lat.toFixed(2)}s`);
      if (cd != null) parts.push(`CD: ${cd.toFixed(5)}`);
      showToast(parts.join(' · '), 'success');
    }
  };

  const selectedItem = items.find((i) => i.id === selectedId) || null;
  const totalVerts = items.reduce((sum, it) => sum + (it.vertexCount ?? 0), 0);
  const totalFaces = items.reduce((sum, it) => sum + (it.faceCount ?? 0), 0);

  const menuItems = {
    file: [
      {
        label: 'Import Mesh (.glb, .gltf, .obj)...',
        action: () => meshImportInputRef.current?.click(),
      },
      { divider: true },
      {
        label: 'Save Scene (Browser)',
        disabled: items.length === 0,
        action: () => {
          onSaveLocal();
          showToast('Scene saved to browser storage.');
        },
      },
      {
        label: 'Open Saved Scene (Browser)',
        disabled: !hasSavedLocal,
        action: () => onLoadLocal(),
      },
      {
        label: 'Export Scene (.json)',
        disabled: items.length === 0,
        action: () => onExportJson(),
      },
      {
        label: 'Open Scene (.json)...',
        action: () => sceneJsonInputRef.current?.click(),
      },
      { divider: true },
      {
        label: 'Export GLB',
        disabled: items.length === 0,
        action: () => viewerRef.current?.exportGlb(),
      },
      {
        label: 'Export OBJ',
        disabled: items.length === 0,
        action: () => viewerRef.current?.exportObj(),
      },
      {
        label: 'Save Image (PNG)',
        action: () => viewerRef.current?.saveImage(),
      },
    ],
    edit: [
      { label: 'Undo', shortcut: 'Ctrl+Z', disabled: !canUndo, action: onUndo },
      { label: 'Redo', shortcut: 'Ctrl+Shift+Z', disabled: !canRedo, action: onRedo },
      { divider: true },
      {
        label: 'Duplicate',
        shortcut: 'Shift+D',
        disabled: !selectedId,
        action: () => selectedId && onDuplicateItem(selectedId),
      },
      {
        label: 'Delete',
        shortcut: 'X',
        disabled: !selectedId,
        action: () => selectedId && onRemoveItem(selectedId),
      },
      { divider: true },
      {
        label: 'Clear Scene',
        disabled: items.length === 0,
        action: onClearAll,
      },
    ],
    add: [
      {
        label: 'From Demo Gallery...',
        action: () => setAddModal('gallery'),
      },
      {
        label: 'From Photo...',
        action: () => {
          setModalMetrics(null);
          setAddModal('photo');
        },
      },
    ],
    render: [
      {
        label: 'Save Image (PNG)',
        action: () => viewerRef.current?.saveImage(),
      },
      {
        label: turntable ? 'Disable Turntable' : 'Enable Turntable',
        action: () => setTurntable((t) => !t),
      },
      { divider: true },
      {
        label: 'Frame Selected',
        shortcut: 'F',
        disabled: !selectedId,
        action: () => viewerRef.current?.frameSelected(),
      },
      {
        label: 'Frame All',
        shortcut: 'Home',
        action: () => viewerRef.current?.frameAll(),
      },
    ],
  };

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-[var(--bg-panel)] text-[var(--text)] select-none">
      {/* Hidden File Inputs for Menu Actions */}
      <input
        ref={sceneJsonInputRef}
        type="file"
        accept="application/json,.json"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onImportJson(file);
          e.target.value = '';
        }}
      />
      <input
        ref={meshImportInputRef}
        type="file"
        accept=".glb,.gltf,.obj"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) handleImportMeshFile(file);
          e.target.value = '';
        }}
      />

      {/* Slim Top Bar: Logo, Single Mesh / Studio switch, Menus, Mode dropdown */}
      <header className="h-8 px-2 bg-[var(--bg-panel)] border-b border-[var(--border)] flex items-center justify-between gap-2 flex-shrink-0 z-30">
        <div className="flex items-center gap-2 min-w-0">
          {/* Logo */}
          <button
            type="button"
            onClick={onGoLanding}
            className="flex items-center gap-1.5 px-1.5 h-6 rounded-[var(--radius)] hover:bg-[var(--bg-hover)] text-[var(--text)]"
            title="Back to landing page"
          >
            <CraneLogo className="w-4 h-4 text-[var(--accent)]" />
            <span className="font-semibold text-[12px] tracking-tight text-white">
              Crane
            </span>
          </button>

          <div className="w-px h-4 bg-[var(--border)]" aria-hidden="true" />

          {/* Single Mesh / Studio Switch */}
          <SegmentedControl
            ariaLabel="Viewer mode"
            value={viewerMode}
            onChange={onViewerModeChange}
            options={[
              { id: 'single', label: 'Single Mesh', icon: Box },
              { id: 'studio', label: 'Studio', icon: Sparkles, badge: items.length },
            ]}
          />

          <div className="w-px h-4 bg-[var(--border)]" aria-hidden="true" />

          {/* Menu Bar (File, Edit, Add, Render) */}
          <nav ref={menuBarRef} aria-label="Studio menus" className="relative flex items-center gap-0.5 text-[11px]">
            {[
              { id: 'file', label: 'File' },
              { id: 'edit', label: 'Edit' },
              { id: 'add', label: 'Add' },
              { id: 'render', label: 'Render' },
            ].map((menu) => {
              const isOpen = openMenu === menu.id;
              return (
                <div key={menu.id} className="relative">
                  <button
                    type="button"
                    onClick={() => setOpenMenu(isOpen ? null : menu.id)}
                    onMouseEnter={() => {
                      if (openMenu && openMenu !== menu.id) setOpenMenu(menu.id);
                    }}
                    className={`px-2 h-6 rounded-[var(--radius)] transition-colors ${
                      isOpen
                        ? 'bg-[var(--accent)] text-white font-medium'
                        : 'text-[var(--text)] hover:bg-[var(--bg-hover)]'
                    }`}
                  >
                    {menu.label}
                  </button>

                  {isOpen && (
                    <div className="absolute left-0 top-7 min-w-[210px] py-1 bg-[var(--bg-panel)] border border-[var(--border)] rounded-[var(--radius)] z-50">
                      {menuItems[menu.id].map((entry, idx) =>
                        entry.divider ? (
                          <div key={`div-${idx}`} className="my-1 border-t border-[var(--border)]" />
                        ) : (
                          <button
                            key={entry.label}
                            type="button"
                            disabled={entry.disabled}
                            onClick={() => {
                              setOpenMenu(null);
                              entry.action?.();
                            }}
                            className="w-full px-3 h-6 flex items-center justify-between text-left text-[11px] text-[var(--text)] hover:bg-[var(--accent)] hover:text-white disabled:opacity-40 disabled:pointer-events-none"
                          >
                            <span>{entry.label}</span>
                            {entry.shortcut && (
                              <span className="text-[10px] font-mono opacity-70 ml-4">
                                {entry.shortcut}
                              </span>
                            )}
                          </button>
                        )
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </nav>

          <div className="w-px h-4 bg-[var(--border)]" aria-hidden="true" />

          {/* Mode Dropdown (Object Mode / Edit Mode) */}
          <select
            aria-label="Interaction mode"
            value={studioMode}
            onChange={(e) => setStudioMode(e.target.value)}
            className="h-[22px] px-2 rounded-[var(--radius)] bg-[var(--bg-input)] border border-[var(--border)] text-[11px] text-[var(--text)] focus:outline-none focus:border-[var(--accent)]"
          >
            <option value="object">Object Mode</option>
            <option value="edit">Edit Mode</option>
          </select>
        </div>

        {/* Toast Banner */}
        {toast && (
          <div
            className={`px-2.5 h-6 rounded-[var(--radius)] text-[11px] flex items-center gap-2 border ${
              toast.kind === 'error'
                ? 'bg-[#3d1e1e] border-[#e64553] text-[#ffb3b8]'
                : toast.kind === 'success'
                ? 'bg-[#23331e] border-[#88c043] text-[#c4e89c]'
                : 'bg-[var(--bg-input)] border-[var(--accent)] text-[var(--text)]'
            }`}
          >
            <span>{toast.message}</span>
          </div>
        )}
      </header>

      {/* Main Blender Grid: Left Tool Strip | Center Viewport | Right Sidebar */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {/* Left: Narrow Vertical Tool Strip */}
        <aside
          aria-label="Viewport tools"
          className="w-10 flex-shrink-0 bg-[var(--bg-panel)] border-r border-[var(--border)] flex flex-col items-center py-1.5 gap-1"
        >
          {[
            { id: 'select', label: 'Select', icon: MousePointer },
            { id: 'translate', label: 'Move (G)', icon: Move },
            { id: 'rotate', label: 'Rotate (R)', icon: RotateCw },
            { id: 'scale', label: 'Scale (S)', icon: Maximize2 },
          ].map((tool) => (
            <IconButton
              key={tool.id}
              icon={tool.icon}
              size="md"
              label={tool.label}
              active={toolMode === tool.id && studioMode === 'object'}
              onClick={() => {
                setStudioMode('object');
                setToolMode(tool.id);
              }}
            />
          ))}

          <div className="w-5 h-px bg-[var(--border)] my-0.5" aria-hidden="true" />

          <IconButton
            icon={Magnet}
            size="md"
            label="Soft Edit (Tab)"
            active={studioMode === 'edit'}
            onClick={() => {
              setStudioMode('edit');
              setToolMode('soft');
            }}
          />
        </aside>

        {/* Center: Full-height 3D Viewport (with drag-and-drop import) */}
        <main
          className="flex-1 min-w-0 min-h-0 relative flex flex-col"
          onDragOver={(e) => {
            if (e.dataTransfer?.types?.includes('Files')) {
              e.preventDefault();
              setIsDraggingFile(true);
            }
          }}
          onDragLeave={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget)) {
              setIsDraggingFile(false);
            }
          }}
          onDrop={(e) => {
            e.preventDefault();
            setIsDraggingFile(false);
            const file = e.dataTransfer?.files?.[0];
            if (file) handleImportMeshFile(file);
          }}
        >
          {/* Edit Mode Soft-Selection Toolbar */}
          {studioMode === 'edit' && (
            <div className="h-7 px-2.5 bg-[var(--bg-header)] border-b border-[var(--border)] flex items-center justify-between gap-3 text-[11px] text-[var(--text)] flex-shrink-0 z-10">
              <div className="flex items-center gap-3">
                <span className="text-[var(--accent)] font-medium">Soft Edit</span>

                <label className="flex items-center gap-1.5">
                  <span className="text-[var(--text-muted)]">Falloff</span>
                  <select
                    aria-label="Soft selection falloff"
                    value={softFalloff}
                    onChange={(e) => setSoftFalloff(e.target.value)}
                    className="h-[20px] px-1.5 rounded-[var(--radius)] bg-[var(--bg-input)] border border-[var(--border)] text-[11px] text-[var(--text)] focus:outline-none focus:border-[var(--accent)]"
                  >
                    <option value="smooth">Smooth</option>
                    <option value="linear">Linear</option>
                    <option value="sharp">Sharp</option>
                  </select>
                </label>

                <label className="flex items-center gap-1.5">
                  <span className="text-[var(--text-muted)]">Radius</span>
                  <input
                    type="range"
                    min="0.05"
                    max="3.0"
                    step="0.05"
                    value={softRadius}
                    onChange={(e) => setSoftRadius(parseFloat(e.target.value))}
                    aria-label="Soft selection radius"
                    className="w-24 accent-[var(--accent)] cursor-pointer"
                  />
                  <span className="font-mono text-[10px] w-8 tabular-nums">
                    {softRadius.toFixed(2)}
                  </span>
                </label>

                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={softConnectedOnly}
                    onChange={(e) => setSoftConnectedOnly(e.target.checked)}
                    className="accent-[var(--accent)] rounded-[var(--radius)]"
                  />
                  <span>Connected only</span>
                </label>
              </div>

              <div className="flex items-center gap-2">
                <span className="hidden md:inline text-[10px] text-[var(--text-muted)] font-mono">
                  Wheel: Radius · Drag: Pull surface
                </span>
                <button
                  type="button"
                  disabled={!selectedId}
                  onClick={() => {
                    if (selectedId) {
                      onResetMeshEdits?.(selectedId);
                      showToast('Mesh restored to original geometry.');
                    }
                  }}
                  className="px-2 h-[20px] rounded-[var(--radius)] bg-[var(--bg-hover)] hover:bg-[#3d3d3d] border border-[var(--border)] text-[11px] text-[var(--text)] flex items-center gap-1 disabled:opacity-40"
                >
                  <RotateCcw className="w-3 h-3 text-[var(--accent)]" />
                  <span>Reset Mesh</span>
                </button>
              </div>
            </div>
          )}

          <div className="flex-1 min-h-0 relative">
            <StudioViewer
              ref={viewerRef}
              items={items}
              selectedId={selectedId}
              onSelect={onSelect}
              template={template}
              onTemplateChange={onTemplateChange}
              onRemoveItem={onRemoveItem}
              onDuplicateItem={onDuplicateItem}
              onClearAll={onClearAll}
              onUpdateItemTransform={onUpdateTransform}
              canUndo={canUndo}
              canRedo={canRedo}
              onUndo={onUndo}
              onRedo={onRedo}
              toolMode={toolMode}
              studioMode={studioMode}
              shadingMode={shadingMode}
              onShadingModeChange={setShadingMode}
              wireframeOverlay={wireframeOverlay}
              onWireframeOverlayChange={setWireframeOverlay}
              showGrid={showGrid}
              onShowGridChange={setShowGrid}
              showAxes={showAxes}
              onShowAxesChange={setShowAxes}
              groundSnap={groundSnap}
              onGroundSnapChange={setGroundSnap}
              gridSnap={gridSnap}
              onGridSnapChange={setGridSnap}
              turntable={turntable}
              onTurntableChange={setTurntable}
              onUpdateItemStats={onUpdateItemStats}
              onMeshError={(failedId) => {
                onRemoveItem?.(failedId);
                showToast('Unsupported file', 'error');
              }}
              softFalloff={softFalloff}
              softRadius={softRadius}
              onSoftRadiusChange={setSoftRadius}
              softConnectedOnly={softConnectedOnly}
              onUpdateMeshEdits={onUpdateMeshEdits}
              blenderHeader
            />
          </div>

          {isDraggingFile && (
            <div className="absolute inset-0 z-30 bg-[#1a1a1a]/75 border-2 border-dashed border-[var(--accent)] flex items-center justify-center pointer-events-none">
              <div className="px-4 py-2 rounded-[var(--radius)] bg-[var(--bg-panel)] border border-[var(--accent)] text-xs font-medium text-[var(--text)]">
                Drop .glb, .gltf, or .obj to import
              </div>
            </div>
          )}
        </main>

        {/* Right: Outliner & Properties (280px) */}
        <StudioPanel
          items={items}
          selectedId={selectedId}
          onSelect={onSelect}
          onToggleVisibility={onToggleVisibility}
          onDuplicate={onDuplicateItem}
          onDelete={onRemoveItem}
          onAddCurrent={onAddCurrent}
          canAddCurrent={canAddCurrent}
          onUpdateTransform={onUpdateTransform}
          onSnapToGround={onSnapToGround}
          onSaveLocal={onSaveLocal}
          onLoadLocal={onLoadLocal}
          hasSavedLocal={hasSavedLocal}
          savedNotice={savedNotice}
          onExportJson={onExportJson}
          onImportJson={onImportJson}
        />
      </div>

      {/* Bottom: 24px Status Bar */}
      <footer className="h-6 px-2.5 bg-[var(--bg-panel)] border-t border-[var(--border)] flex items-center justify-between text-[11px] text-[var(--text-muted)] flex-shrink-0">
        <div className="flex items-center gap-3 truncate">
          <span>
            Active:{' '}
            <strong className="text-[var(--text)] font-medium">
              {selectedItem ? selectedItem.label : 'None'}
            </strong>
          </span>
          <span className="font-mono text-[10px]">
            {selectedItem
              ? `${(selectedItem.vertexCount ?? 0).toLocaleString()} Verts | ${(selectedItem.faceCount ?? 0).toLocaleString()} Faces`
              : `Scene: ${items.length} Objects | ${totalVerts.toLocaleString()} Verts | ${totalFaces.toLocaleString()} Faces`}
          </span>
        </div>

        <div className="hidden sm:flex items-center gap-3 text-[10px] font-mono">
          <span>G Move</span>
          <span>R Rotate</span>
          <span>S Scale</span>
          <span>Tab Edit</span>
          <span>F Frame</span>
          <span>Z Shading</span>
        </div>
      </footer>

      {/* Add > From Demo Gallery Modal */}
      {addModal === 'gallery' && (
        <div
          className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4"
          onClick={() => !isProcessing && setAddModal(null)}
        >
          <div
            className="w-full max-w-2xl bg-[var(--bg-panel)] border border-[var(--border)] rounded-[var(--radius)] overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <PanelHeader
              title={`Add from Demo Gallery${isProcessing ? ' · Reconstructing...' : ''}`}
              right={
                <IconButton
                  icon={X}
                  size="xs"
                  label="Close"
                  disabled={isProcessing}
                  onClick={() => setAddModal(null)}
                />
              }
            />
            <div className="p-2.5 max-h-[75vh] overflow-y-auto">
              <UploadPanel
                section="gallery"
                presets={presets}
                selectedPreset={selectedPreset}
                onSelectPreset={handleDemoGallerySelect}
                isProcessing={isProcessing}
              />
            </div>
          </div>
        </div>
      )}

      {/* Add > From Photo Modal */}
      {addModal === 'photo' && (
        <div
          className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4"
          onClick={() => !isProcessing && setAddModal(null)}
        >
          <div
            className="w-full max-w-xl bg-[var(--bg-panel)] border border-[var(--border)] rounded-[var(--radius)] overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <PanelHeader
              title="Add from Photo Reconstruction"
              right={
                <IconButton
                  icon={X}
                  size="xs"
                  label="Close"
                  disabled={isProcessing}
                  onClick={() => setAddModal(null)}
                />
              }
            />
            <div className="p-2.5 max-h-[75vh] overflow-y-auto flex flex-col gap-2.5">
              <UploadPanel
                section="upload"
                selectedFile={selectedFile}
                onFileChange={onFileChange}
                category={category}
                onCategoryChange={onCategoryChange}
                normalize={normalize}
                onNormalizeChange={onNormalizeChange}
                errorMessage={errorMessage}
                onSubmit={handlePhotoReconstruct}
                isProcessing={isProcessing}
              />

              {modalMetrics && (
                <div className="p-2 rounded-[var(--radius)] bg-[var(--bg-input)] border border-[#88c043] text-[11px] flex items-center justify-between">
                  <span className="text-[#88c043] font-medium">
                    Added {modalMetrics.category} to scene
                  </span>
                  <span className="font-mono text-[var(--text)]">
                    {modalMetrics.latency != null ? `Latency: ${modalMetrics.latency.toFixed(3)}s` : ''}
                    {modalMetrics.chamfer != null
                      ? ` · Chamfer: ${modalMetrics.chamfer.toFixed(6)}`
                      : ''}
                  </span>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
