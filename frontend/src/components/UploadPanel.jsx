import React, { useState } from 'react';
import { Upload, Sparkles, Image as ImageIcon, CheckCircle2, AlertCircle } from 'lucide-react';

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
    <div className="flex flex-col gap-5 p-5 bg-slate-900/60 border border-slate-800 rounded-2xl backdrop-blur-sm">
      {/* Section 1: Presets for Instant Demo */}
      <div>
        <div className="flex items-center justify-between mb-3">
          <label className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-blue-400" />
            <span>Instant Demo Gallery</span>
          </label>
          <span className="text-[11px] text-slate-400">1-click test objects</span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
          {presets.map((preset) => {
            const isSelected = selectedPreset?.id === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => onSelectPreset(preset)}
                className={`relative flex flex-col items-center p-2 rounded-xl border text-left transition-all ${
                  isSelected
                    ? 'border-blue-500 bg-blue-950/40 shadow-md shadow-blue-500/10 ring-1 ring-blue-500'
                    : 'border-slate-800 hover:border-slate-700 bg-slate-950/40 hover:bg-slate-800/40'
                }`}
              >
                {isSelected && (
                  <CheckCircle2 className="absolute top-1.5 right-1.5 w-4 h-4 text-blue-400" />
                )}
                <img
                  src={preset.image_url}
                  alt={preset.name}
                  className="w-14 h-14 object-cover rounded-lg mb-1.5 border border-slate-800/60"
                />
                <span className="text-xs font-medium text-slate-200 text-center truncate w-full">
                  {preset.name}
                </span>
                <span className="text-[10px] text-slate-400 capitalize">
                  {preset.category}
                </span>
                {preset.gt_chamfer != null && (
                  <span className="text-[9px] text-emerald-400 font-mono">
                    CD: {preset.gt_chamfer.toFixed(6)}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      </div>

      <div className="relative flex items-center justify-center my-1">
        <div className="border-t border-slate-800 w-full" />
        <span className="bg-slate-900 px-3 text-[11px] uppercase tracking-wider text-slate-400 absolute">
          or upload custom 2d photo
        </span>
      </div>

      {/* Section 2: Drag & Drop Custom Upload */}
      <div>
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
          className={`relative border-2 border-dashed rounded-xl p-5 text-center transition-all cursor-pointer flex flex-col items-center justify-center gap-2 ${
            dragOver
              ? 'border-blue-500 bg-blue-950/20'
              : selectedFile
              ? 'border-emerald-500/60 bg-emerald-950/10'
              : 'border-slate-800 hover:border-slate-700 bg-slate-950/30'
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
            <div className="flex items-center gap-3">
              <div className="w-12 h-12 rounded-lg overflow-hidden border border-emerald-500/40 bg-slate-900 flex-shrink-0">
                <img
                  src={URL.createObjectURL(selectedFile)}
                  alt="Preview"
                  className="w-full h-full object-cover"
                />
              </div>
              <div className="text-left">
                <p className="text-xs font-medium text-slate-200 truncate max-w-[200px]">
                  {selectedFile.name}
                </p>
                <p className="text-[11px] text-emerald-400">Custom image ready</p>
              </div>
            </div>
          ) : (
            <>
              <div className="w-10 h-10 rounded-full bg-slate-800/80 flex items-center justify-center text-slate-400">
                <Upload className="w-5 h-5 text-blue-400" />
              </div>
              <div>
                <p className="text-xs font-medium text-slate-300">
                  Click to browse or drop product photo
                </p>
                <p className="text-[11px] text-slate-400">
                  PNG, JPG up to 15MB (Single object centered)
                </p>
              </div>
            </>
          )}
        </div>

        {errorMessage && (
          <div className="mt-2.5 flex items-start gap-2 p-2.5 rounded-xl bg-red-950/50 border border-red-500/40 text-xs text-red-200">
            <AlertCircle className="w-4 h-4 text-red-400 flex-shrink-0 mt-0.5" />
            <span>{errorMessage}</span>
          </div>
        )}
      </div>

      {/* Background removal & gallery framing toggle */}
      <div className="flex items-start justify-between gap-3 p-3 rounded-xl bg-slate-950/40 border border-slate-800/80">
        <div>
          <label
            htmlFor="auto-frame-toggle"
            className="text-xs font-medium text-slate-200 cursor-pointer block"
          >
            Background removal &amp; framing
          </label>
          <p className="text-[11px] text-slate-400 mt-0.5">
            Removes background (rembg), places on white, and scales to match gallery images.
          </p>
        </div>
        <input
          id="auto-frame-toggle"
          type="checkbox"
          checked={normalize}
          onChange={(e) => onNormalizeChange && onNormalizeChange(e.target.checked)}
          className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-blue-600 focus:ring-blue-500 cursor-pointer flex-shrink-0"
        />
      </div>

      {/* Section 3: Object Category Selection & Action Button */}
      <div className="flex flex-col sm:flex-row items-center gap-3">
        <div className="w-full sm:w-1/3">
          <label className="block text-[11px] font-medium text-slate-400 mb-1">
            Category Prior
          </label>
          <select
            value={category}
            onChange={(e) => onCategoryChange(e.target.value)}
            className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-xl text-xs text-slate-200 focus:outline-none focus:border-blue-500"
          >
            <option value="airplane">Airplane (02691156)</option>
            <option value="car">Car (02958343)</option>
            <option value="chair">Chair (03001627)</option>
          </select>
        </div>

        <div className="w-full sm:w-2/3 sm:self-end">
          <button
            type="button"
            disabled={isProcessing}
            onClick={onSubmit}
            className={`w-full py-2.5 px-4 rounded-xl text-xs font-semibold flex items-center justify-center gap-2 transition-all shadow-lg ${
              isProcessing
                ? 'bg-blue-600/50 cursor-not-allowed text-slate-300'
                : 'bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white shadow-blue-600/20 active:scale-[0.99]'
            }`}
          >
            {isProcessing ? (
              <>
                <div className="w-4 h-4 border-2 border-white/20 border-t-white rounded-full animate-spin" />
                <span>Running Mesh Deformation...</span>
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4 text-blue-200" />
                <span>Reconstruct 3D Mesh</span>
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
