import React, { useState } from 'react';
import { Upload, Sparkles, CheckCircle2, AlertCircle } from 'lucide-react';
import PanelHeader from './ui/PanelHeader';

export default function UploadPanel({
  presets = [],
  selectedPreset,
  onSelectPreset,
  selectedFile,
  onFileChange,
  category,
  onCategoryChange,
  normalize = true,
  onNormalizeChange,
  errorMessage,
  onSubmit,
  isProcessing,
  section = 'all', // 'all' | 'gallery' | 'upload'
}) {
  const [dragOver, setDragOver] = useState(false);

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      onFileChange(e.dataTransfer.files[0]);
    }
  };

  return (
    <div className="flex flex-col bg-[var(--bg-panel)] border border-[var(--border)] rounded-[var(--radius)] overflow-hidden">
      {section !== 'gallery' && (
        <PanelHeader
          title="Reconstruct 3D mesh"
          icon={Sparkles}
          right={
            <span className="text-[11px] text-[var(--text-muted)]">Demo gallery or photo</span>
          }
        />
      )}

      <div className="flex flex-col gap-3 p-2.5">
        {/* Section 1: Presets for Instant Demo */}
        {(section === 'all' || section === 'gallery') && (
          <div>
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-[12px] font-medium text-[var(--text)]">
                Instant demo gallery
              </span>
              <span className="text-[11px] text-[var(--text-muted)]">1-click test objects</span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
              {presets.map((preset) => {
                const isSelected = selectedPreset?.id === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    disabled={isProcessing}
                    onClick={() => onSelectPreset(preset)}
                    className={`relative flex flex-col items-center p-1.5 rounded-[var(--radius)] border text-left transition-colors ${
                      isSelected
                        ? 'border-[var(--accent)] bg-[var(--bg-hover)]'
                        : 'border-[var(--border)] hover:border-[#383838] bg-[var(--bg-input)] hover:bg-[var(--bg-hover)]'
                    } disabled:opacity-50`}
                  >
                    {isSelected && (
                      <CheckCircle2 className="absolute top-1 right-1 w-3.5 h-3.5 text-[var(--accent)]" />
                    )}
                    <img
                      src={preset.image_url}
                      alt={preset.name}
                      className="w-12 h-12 object-cover rounded-[var(--radius)] mb-1 border border-[var(--border)]"
                    />
                    <span className="text-[11px] font-medium text-[var(--text)] text-center truncate w-full">
                      {preset.name}
                    </span>
                    <span className="text-[10px] text-[var(--text-muted)] capitalize">
                      {preset.category}
                    </span>
                    {preset.gt_chamfer != null && (
                      <span className="text-[9px] text-[#88c043] font-mono">
                        CD: {preset.gt_chamfer.toFixed(6)}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {section === 'all' && (
          <div className="relative flex items-center justify-center my-0.5">
            <div className="border-t border-[var(--border)] w-full" />
            <span className="bg-[var(--bg-panel)] px-2 text-[11px] text-[var(--text-muted)] absolute">
              or upload custom photo
            </span>
          </div>
        )}

        {/* Section 2: Drag & Drop Custom Upload */}
        {(section === 'all' || section === 'upload') && (
          <>
            <div>
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={handleDrop}
                className={`relative border border-dashed rounded-[var(--radius)] p-3 text-center transition-colors cursor-pointer flex flex-col items-center justify-center gap-1.5 ${
                  dragOver || selectedFile
                    ? 'border-[var(--accent)] bg-[var(--bg-hover)]'
                    : 'border-[#3a3a3a] hover:border-[#4a4a4a] bg-[var(--bg-input)]'
                }`}
                onClick={() => document.getElementById('image-upload-input').click()}
              >
                <input
                  id="image-upload-input"
                  type="file"
                  accept="image/png, image/jpeg, image/webp"
                  className="hidden"
                  onChange={(e) => {
                    if (e.target.files && e.target.files[0]) {
                      onFileChange(e.target.files[0]);
                    }
                  }}
                />

                {selectedFile ? (
                  <div className="flex items-center gap-2.5">
                    <div className="w-10 h-10 rounded-[var(--radius)] overflow-hidden border border-[var(--accent)] bg-[var(--bg-panel)] flex-shrink-0">
                      <img
                        src={URL.createObjectURL(selectedFile)}
                        alt="Preview"
                        className="w-full h-full object-cover"
                      />
                    </div>
                    <div className="text-left">
                      <p className="text-[11px] font-medium text-[var(--text)] truncate max-w-[200px]">
                        {selectedFile.name}
                      </p>
                      <p className="text-[10px] text-[#88c043]">Custom image ready</p>
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="w-7 h-7 rounded-[var(--radius)] bg-[var(--bg-panel)] border border-[var(--border)] flex items-center justify-center text-[var(--accent)]">
                      <Upload className="w-3.5 h-3.5" />
                    </div>
                    <div>
                      <p className="text-[11px] font-medium text-[var(--text)]">
                        Click to browse or drop product photo
                      </p>
                      <p className="text-[10px] text-[var(--text-muted)]">
                        PNG, JPG up to 15MB (single object centered)
                      </p>
                    </div>
                  </>
                )}
              </div>

              {errorMessage && (
                <div className="mt-2 flex items-start gap-2 p-2 rounded-[var(--radius)] bg-[#3d1e1e] border border-[#e64553] text-[11px] text-[#ffb3b8]">
                  <AlertCircle className="w-3.5 h-3.5 text-[#e64553] flex-shrink-0 mt-0.5" />
                  <span>{errorMessage}</span>
                </div>
              )}
            </div>

            {/* Background removal & gallery framing toggle */}
            <div className="flex items-start justify-between gap-2 p-2 rounded-[var(--radius)] bg-[var(--bg-input)] border border-[var(--border)]">
              <div>
                <label
                  htmlFor="auto-frame-toggle"
                  className="text-[11px] font-medium text-[var(--text)] cursor-pointer block"
                >
                  Background removal &amp; framing
                </label>
                <p className="text-[10px] text-[var(--text-muted)] mt-0.5">
                  Removes background (rembg), places on white, and scales to match gallery images.
                </p>
              </div>
              <input
                id="auto-frame-toggle"
                type="checkbox"
                checked={normalize}
                onChange={(e) => onNormalizeChange && onNormalizeChange(e.target.checked)}
                className="mt-0.5 h-3.5 w-3.5 rounded-[var(--radius)] border-[var(--border)] bg-[var(--bg-panel)] accent-[var(--accent)] cursor-pointer flex-shrink-0"
              />
            </div>

            {/* Section 3: Object Category Selection & Action Button */}
            <div className="flex flex-col sm:flex-row items-center gap-2">
              <div className="w-full sm:w-2/5">
                <label className="block text-[10px] text-[var(--text-muted)] mb-1">
                  Category prior
                </label>
                <select
                  value={category}
                  onChange={(e) => onCategoryChange(e.target.value)}
                  className="w-full h-[26px] px-2 bg-[var(--bg-input)] border border-[var(--border)] rounded-[var(--radius)] text-[11px] text-[var(--text)] focus:outline-none focus:border-[var(--accent)]"
                >
                  <option value="airplane">Airplane (02691156)</option>
                  <option value="car">Car (02958343)</option>
                  <option value="chair">Chair (03001627)</option>
                </select>
              </div>

              <div className="w-full sm:w-3/5 sm:self-end">
                <button
                  type="button"
                  disabled={isProcessing}
                  onClick={onSubmit}
                  className={`w-full h-[26px] px-3 rounded-[var(--radius)] text-[11px] font-medium flex items-center justify-center gap-1.5 transition-colors ${
                    isProcessing
                      ? 'bg-[var(--accent)]/50 cursor-not-allowed text-white/70'
                      : 'bg-[var(--accent)] hover:bg-[var(--accent-hover)] text-white'
                  }`}
                >
                  {isProcessing ? (
                    <>
                      <div className="w-3 h-3 border-2 border-white/25 border-t-white rounded-full animate-spin" />
                      <span>Reconstructing...</span>
                    </>
                  ) : (
                    <>
                      <Sparkles className="w-3.5 h-3.5" />
                      <span>Reconstruct 3D mesh</span>
                    </>
                  )}
                </button>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
