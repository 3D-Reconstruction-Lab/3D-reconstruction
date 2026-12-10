import React, { useRef, useState } from 'react';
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
import ScrubInput from './ScrubInput';
import PanelHeader from './ui/PanelHeader';
import IconButton from './ui/IconButton';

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
  const [outlinerOpen, setOutlinerOpen] = useState(true);
  const [propertiesOpen, setPropertiesOpen] = useState(true);
  const selectedItem = items.find((item) => item.id === selectedId) || null;

  const pos = selectedItem?.transform?.position || [0, 0, 0];
  const rotRad = selectedItem?.transform?.rotation || [0, 0, 0];
  const rotDeg = rotRad.map((r) => roundVal(r * RAD_TO_DEG, 1));
  const scl = selectedItem?.transform?.scale || [1, 1, 1];

  const handleAxisChange = (field, axisIdx, rawValue, recordHistory = true) => {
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

    onUpdateTransform(
      selectedItem.id,
      {
        position: nextPos,
        rotation: nextRot,
        scale: nextScale,
      },
      recordHistory
    );
  };

  return (
    <aside
      aria-label="Scene Outliner and Properties"
      className="w-[280px] flex-shrink-0 h-full bg-[var(--bg-panel)] border-l border-[var(--border)] flex flex-col overflow-hidden text-[var(--text)] select-none"
    >
      {/* Top Section: Outliner (collapsible) */}
      <div className={`flex flex-col min-h-0 ${outlinerOpen ? 'flex-1' : 'flex-shrink-0'}`}>
        <PanelHeader
          title={`Outliner (${items.length})`}
          icon={Layers}
          collapsible
          isOpen={outlinerOpen}
          onToggle={() => setOutlinerOpen((v) => !v)}
          right={
            <>
              {canAddCurrent && (
                <button
                  type="button"
                  onClick={onAddCurrent}
                  className="px-1.5 h-[20px] rounded-[var(--radius)] bg-[var(--accent)] hover:bg-[var(--accent-hover)] text-white text-[11px] font-medium flex items-center gap-0.5"
                  title="Add current reconstructed mesh to Studio"
                >
                  <Plus className="w-3 h-3" aria-hidden="true" />
                  <span>Add</span>
                </button>
              )}
              <IconButton
                icon={Save}
                size="xs"
                label="Save scene"
                title="Save scene to browser storage"
                disabled={items.length === 0}
                onClick={onSaveLocal}
              />
              <IconButton
                icon={FolderOpen}
                size="xs"
                label="Load saved scene"
                title="Load saved scene from browser storage"
                disabled={!hasSavedLocal}
                onClick={onLoadLocal}
              />
              <IconButton
                icon={Download}
                size="xs"
                label="Export scene JSON"
                title="Export scene config (.json)"
                disabled={items.length === 0}
                onClick={onExportJson}
              />
              <IconButton
                icon={Upload}
                size="xs"
                label="Import scene JSON"
                title="Import scene config (.json)"
                onClick={() => fileInputRef.current?.click()}
              />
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
            </>
          }
        />

        {outlinerOpen && (
          <div className="flex-1 min-h-0 overflow-y-auto p-1.5 flex flex-col gap-1">
            {savedNotice && (
              <div className="text-[11px] text-[#88c043] px-2 py-1 rounded-[var(--radius)] bg-[var(--bg-input)] border border-[var(--border)]">
                {savedNotice}
              </div>
            )}

            {items.length === 0 ? (
              <div className="flex-1 flex items-center justify-center p-3 text-center">
                <p className="text-[11px] text-[var(--text-muted)]">
                  Scene Collection is empty. Use Add menu or drop a mesh.
                </p>
              </div>
            ) : (
              <ul aria-label="Scene objects" className="flex flex-col gap-0.5">
                {items.map((item) => {
                  const isSelected = item.id === selectedId;
                  const isVisible = item.visible !== false;
                  return (
                    <li
                      key={item.id}
                      className={`h-[24px] flex items-center justify-between gap-1 px-1.5 rounded-[var(--radius)] border ${
                        isSelected
                          ? 'bg-[var(--bg-hover)] border-[var(--select)] text-[var(--text)]'
                          : 'bg-transparent border-transparent text-[var(--text)] hover:bg-[var(--bg-hover)]'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => onSelect(item.id)}
                        className="flex-1 text-left flex items-center gap-1.5 min-w-0"
                      >
                        <span
                          className={`text-[11px] truncate ${
                            !isVisible ? 'line-through opacity-50' : ''
                          }`}
                        >
                          {item.label}
                        </span>
                        <span className="text-[10px] font-mono text-[var(--text-muted)] capitalize flex-shrink-0">
                          {item.category}
                        </span>
                      </button>

                      <div className="flex items-center gap-0.5 flex-shrink-0">
                        <IconButton
                          icon={isVisible ? Eye : EyeOff}
                          size="xs"
                          label={isVisible ? `Hide ${item.label}` : `Show ${item.label}`}
                          title={isVisible ? 'Hide object' : 'Show object'}
                          onClick={() => onToggleVisibility(item.id)}
                        />
                        <IconButton
                          icon={Copy}
                          size="xs"
                          label={`Duplicate ${item.label}`}
                          title="Duplicate (Shift+D)"
                          onClick={() => onDuplicate(item.id)}
                        />
                        <IconButton
                          icon={Trash2}
                          size="xs"
                          danger
                          label={`Delete ${item.label}`}
                          title="Delete (X)"
                          onClick={() => onDelete(item.id)}
                        />
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        )}
      </div>

      {/* Bottom Section: Properties (collapsible) */}
      <div className="border-t border-[var(--border)] flex flex-col flex-shrink-0">
        <PanelHeader
          title="Properties"
          icon={Sliders}
          collapsible
          isOpen={propertiesOpen}
          onToggle={() => setPropertiesOpen((v) => !v)}
          right={
            selectedItem && (
              <button
                type="button"
                onClick={() => onSnapToGround(selectedItem.id)}
                className="px-1.5 h-[20px] rounded-[var(--radius)] bg-[var(--bg-hover)] hover:bg-[#3d3d3d] border border-[var(--border)] text-[10px] text-[var(--text)] flex items-center gap-1"
                title="Snap selected object to floor (Y = 0)"
              >
                <ArrowDownToLine className="w-2.5 h-2.5 text-[var(--accent)]" aria-hidden="true" />
                <span>Ground</span>
              </button>
            )
          }
        />

        {propertiesOpen && (
          <div className="p-2 flex flex-col gap-2 bg-[var(--bg-panel)]">
            {!selectedItem ? (
              <p className="text-[11px] text-[var(--text-muted)] py-3 text-center">
                No active object selected.
              </p>
            ) : (
              <>
                <div className="grid grid-cols-2 gap-1.5 px-2 py-1.5 rounded-[var(--radius)] bg-[var(--bg-input)] border border-[var(--border)] text-[11px]">
                  <div className="truncate">
                    <span className="text-[var(--text-muted)] text-[10px] block">Active</span>
                    <span className="text-[var(--text)] font-medium truncate block">
                      {selectedItem.label}
                    </span>
                  </div>
                  <div>
                    <span className="text-[var(--text-muted)] text-[10px] block">Geometry</span>
                    <span className="text-[var(--text)] font-mono text-[10px]">
                      {(selectedItem.vertexCount ?? 2466).toLocaleString()}v /{' '}
                      {(selectedItem.faceCount ?? 4928).toLocaleString()}f
                    </span>
                  </div>
                </div>

                <div className="flex flex-col gap-1">
                  {[
                    { key: 'position', label: 'Location', vals: pos.map((v) => roundVal(v, 2)), step: 0.05, precision: 2, min: -Infinity },
                    { key: 'rotation', label: 'Rotation (°)', vals: rotDeg, step: 1, precision: 1, min: -Infinity },
                    { key: 'scale', label: 'Scale', vals: scl.map((v) => roundVal(v, 2)), step: 0.05, precision: 2, min: 0.05 },
                  ].map((row) => (
                    <div key={row.key} className="flex flex-col gap-0.5">
                      <span className="text-[10px] text-[var(--text-muted)]">{row.label}</span>
                      <div className="grid grid-cols-3 gap-1">
                        {['X', 'Y', 'Z'].map((axis, idx) => (
                          <ScrubInput
                            key={axis}
                            label={axis}
                            value={row.vals[idx]}
                            step={row.step}
                            precision={row.precision}
                            min={row.min}
                            ariaLabel={`${row.label} ${axis}`}
                            onChange={(val, commit) => handleAxisChange(row.key, idx, val, commit)}
                            onCommit={(val) => handleAxisChange(row.key, idx, val, true)}
                          />
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
