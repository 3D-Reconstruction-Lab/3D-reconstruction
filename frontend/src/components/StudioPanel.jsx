import React, { useRef } from 'react';
import {
  Layers,
  Eye,
  EyeOff,
  Copy,
  Trash2,
  Plus,
  ArrowDownToLine,
  Save,
  FolderOpen,
  Download,
  Upload,
  Sliders,
} from 'lucide-react';

const RAD_TO_DEG = 180 / Math.PI;
const DEG_TO_RAD = Math.PI / 180;

function roundVal(val, decimals = 2) {
  const factor = 10 ** decimals;
  return Math.round(val * factor) / factor;
}

export default function StudioPanel({
  items = [],
  selectedId,
  onSelect,
  onToggleVisibility,
  onDuplicate,
  onDelete,
  onAddCurrent,
  canAddCurrent,
  onUpdateTransform,
  onSnapToGround,
  onSaveLocal,
  onLoadLocal,
  hasSavedLocal,
  savedNotice,
  onExportJson,
  onImportJson,
}) {
  const fileInputRef = useRef(null);
  const selectedItem = items.find((item) => item.id === selectedId) || null;
  const focusRing =
    'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500';

  const pos = selectedItem?.transform?.position || [0, 0, 0];
  const rotRad = selectedItem?.transform?.rotation || [0, 0, 0];
  const rotDeg = rotRad.map((r) => roundVal(r * RAD_TO_DEG, 1));
  const scl = selectedItem?.transform?.scale || [1, 1, 1];

  const handleAxisChange = (field, axisIdx, rawValue) => {
    if (!selectedItem) return;
    const num = parseFloat(rawValue);
    if (Number.isNaN(num)) return;

    const nextPos = [...pos];
    const nextRot = [...rotRad];
    const nextScale = [...scl];

    if (field === 'position') {
      nextPos[axisIdx] = num;
    } else if (field === 'rotation') {
      nextRot[axisIdx] = num * DEG_TO_RAD;
    } else if (field === 'scale') {
      nextScale[axisIdx] = Math.max(0.05, num);
    }

    onUpdateTransform(selectedItem.id, {
      position: nextPos,
      rotation: nextRot,
      scale: nextScale,
    });
  };

  return (
    <div className="grid grid-cols-1 md:grid-cols-12 gap-4">
      {/* Left: Scene Hierarchy (#6, #7, #8, #11, #12, #14) */}
      <div className="md:col-span-6 rounded-2xl bg-slate-900/70 border border-slate-800 p-4 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Layers className="w-4 h-4 text-indigo-400" aria-hidden="true" />
            <h3 className="text-xs font-semibold text-slate-200 uppercase tracking-wider">
              Scene Hierarchy ({items.length})
            </h3>
          </div>

          <div className="flex items-center gap-1">
            {canAddCurrent && (
              <button
                type="button"
                onClick={onAddCurrent}
                className={`px-2 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-medium flex items-center gap-1 transition-all ${focusRing}`}
                title="Add current reconstructed mesh to Studio"
              >
                <Plus className="w-3 h-3" aria-hidden="true" />
                <span>Add</span>
              </button>
            )}
            <button
              type="button"
              onClick={onSaveLocal}
              disabled={items.length === 0}
              className={`p-1.5 rounded-lg text-slate-300 hover:bg-slate-800 disabled:opacity-40 disabled:cursor-not-allowed transition-all ${focusRing}`}
              title="Save scene to browser storage"
              aria-label="Save scene"
            >
              <Save className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={onLoadLocal}
              disabled={!hasSavedLocal}
              className={`p-1.5 rounded-lg text-slate-300 hover:bg-slate-800 disabled:opacity-40 disabled:cursor-not-allowed transition-all ${focusRing}`}
              title="Load saved scene from browser storage"
              aria-label="Load saved scene"
            >
              <FolderOpen className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={onExportJson}
              disabled={items.length === 0}
              className={`p-1.5 rounded-lg text-slate-300 hover:bg-slate-800 disabled:opacity-40 disabled:cursor-not-allowed transition-all ${focusRing}`}
              title="Export scene config (.json)"
              aria-label="Export scene JSON"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className={`p-1.5 rounded-lg text-slate-300 hover:bg-slate-800 transition-all ${focusRing}`}
              title="Import scene config (.json)"
              aria-label="Import scene JSON"
            >
              <Upload className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="application/json,.json"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onImportJson(file);
                e.target.value = '';
              }}
            />
          </div>
        </div>

        {savedNotice && (
          <div className="text-[11px] text-emerald-400 font-medium px-2 py-1 rounded-lg bg-emerald-950/40 border border-emerald-800/50">
            {savedNotice}
          </div>
        )}

        {items.length === 0 ? (
          <div className="flex-1 min-h-[120px] flex items-center justify-center rounded-xl bg-slate-950/60 border border-slate-800/80 p-4 text-center">
            <p className="text-xs text-slate-400">
              No objects in scene. Use <span className="text-indigo-400">Add to Studio</span> or{' '}
              <span className="text-indigo-400">+ Add</span> to place meshes.
            </p>
          </div>
        ) : (
          <ul
            aria-label="Scene objects"
            className="flex flex-col gap-1.5 max-h-[210px] overflow-y-auto pr-0.5"
          >
            {items.map((item) => {
              const isSelected = item.id === selectedId;
              const isVisible = item.visible !== false;
              return (
                <li
                  key={item.id}
                  className={`flex items-center justify-between gap-2 px-2.5 py-2 rounded-xl border transition-all ${
                    isSelected
                      ? 'bg-indigo-950/50 border-indigo-500/70 text-white'
                      : 'bg-slate-950/50 border-slate-800/80 text-slate-300 hover:border-slate-700'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelect(item.id)}
                    className={`flex-1 text-left flex items-center gap-2 min-w-0 ${focusRing} rounded`}
                  >
                    <span
                      className={`text-xs font-medium truncate ${
                        !isVisible ? 'line-through opacity-50' : ''
                      }`}
                    >
                      {item.label}
                    </span>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-400 capitalize flex-shrink-0">
                      {item.category}
                    </span>
                  </button>

                  <div className="flex items-center gap-1 flex-shrink-0">
                    <button
                      type="button"
                      onClick={() => onToggleVisibility(item.id)}
                      aria-label={isVisible ? `Hide ${item.label}` : `Show ${item.label}`}
                      title={isVisible ? 'Hide object' : 'Show object'}
                      className={`p-1 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-slate-800 transition-all ${focusRing}`}
                    >
                      {isVisible ? (
                        <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                      ) : (
                        <EyeOff className="w-3.5 h-3.5 text-slate-500" aria-hidden="true" />
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={() => onDuplicate(item.id)}
                      aria-label={`Duplicate ${item.label}`}
                      title="Duplicate object"
                      className={`p-1 rounded-lg text-slate-400 hover:text-blue-300 hover:bg-slate-800 transition-all ${focusRing}`}
                    >
                      <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      onClick={() => onDelete(item.id)}
                      aria-label={`Delete ${item.label}`}
                      title="Delete object"
                      className={`p-1 rounded-lg text-slate-400 hover:text-red-400 hover:bg-red-950/50 transition-all ${focusRing}`}
                    >
                      <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      {/* Right: Object Properties & Numerical Transforms (#10, #16, #20) */}
      <div className="md:col-span-6 rounded-2xl bg-slate-900/70 border border-slate-800 p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sliders className="w-4 h-4 text-blue-400" aria-hidden="true" />
            <h3 className="text-xs font-semibold text-slate-200 uppercase tracking-wider">
              Object Properties
            </h3>
          </div>
          {selectedItem && (
            <button
              type="button"
              onClick={() => onSnapToGround(selectedItem.id)}
              className={`px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] font-medium text-slate-200 flex items-center gap-1 transition-all ${focusRing}`}
              title="Snap selected object to floor (Y = 0)"
            >
              <ArrowDownToLine className="w-3 h-3 text-blue-400" aria-hidden="true" />
              <span>Snap to Ground</span>
            </button>
          )}
        </div>

        {!selectedItem ? (
          <div className="flex-1 min-h-[120px] flex items-center justify-center rounded-xl bg-slate-950/60 border border-slate-800/80 p-4 text-center">
            <p className="text-xs text-slate-400">
              Select an object in the 3D view or hierarchy to inspect and edit exact X, Y, Z
              transforms.
            </p>
          </div>
        ) : (
          <div className="flex flex-col gap-3">
            {/* Metadata summary */}
            <div className="grid grid-cols-3 gap-2 p-2.5 rounded-xl bg-slate-950/60 border border-slate-800/80 text-[11px]">
              <div>
                <span className="text-slate-400 block">Label</span>
                <span className="text-slate-100 font-medium truncate block">
                  {selectedItem.label}
                </span>
              </div>
              <div>
                <span className="text-slate-400 block">Category</span>
                <span className="text-slate-100 font-medium capitalize">
                  {selectedItem.category}
                </span>
              </div>
              <div>
                <span className="text-slate-400 block">Geometry</span>
                <span className="text-slate-200 font-mono">
                  {(selectedItem.vertexCount ?? 2466).toLocaleString()}v /{' '}
                  {(selectedItem.faceCount ?? 4928).toLocaleString()}f
                </span>
              </div>
            </div>

            {/* Numerical X, Y, Z Transforms */}
            <div className="flex flex-col gap-2">
              {[
                { key: 'position', label: 'Position', vals: pos.map((v) => roundVal(v, 2)), step: '0.05' },
                { key: 'rotation', label: 'Rotation (°)', vals: rotDeg, step: '5' },
                { key: 'scale', label: 'Scale', vals: scl.map((v) => roundVal(v, 2)), step: '0.05' },
              ].map((row) => (
                <div key={row.key} className="grid grid-cols-12 items-center gap-1.5">
                  <span className="col-span-3 text-[11px] font-medium text-slate-400">
                    {row.label}
                  </span>
                  {['X', 'Y', 'Z'].map((axis, idx) => (
                    <label key={axis} className="col-span-3 flex items-center gap-1 bg-slate-950 border border-slate-800 rounded-lg px-2 py-1 focus-within:border-blue-500">
                      <span className="text-[10px] font-mono text-slate-500">{axis}</span>
                      <input
                        type="number"
                        step={row.step}
                        value={row.vals[idx]}
                        onChange={(e) => handleAxisChange(row.key, idx, e.target.value)}
                        aria-label={`${row.label} ${axis}`}
                        className="w-full bg-transparent text-xs font-mono text-slate-100 focus:outline-none"
                      />
                    </label>
                  ))}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
