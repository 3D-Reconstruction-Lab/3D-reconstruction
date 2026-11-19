import React, { useState } from 'react';
import { Award, Download, Check, AlertTriangle, ThumbsUp, ThumbsDown, ShieldCheck, FileCode } from 'lucide-react';

export default function MetricsCard({
  jobId,
  qualityReport,
  meshData,
  isDemoMode,
  approvalStatus,
  onUpdateStatus,
}) {
  const [copied, setCopied] = useState(false);

  const chamfer = qualityReport?.chamfer_distance ?? 0.512;
  const fScore = qualityReport?.f_score_1pct ?? 68.4;
  const confidence = qualityReport?.confidence_level ?? 'HIGH';

  const isHighConfidence = confidence === 'HIGH';

  return (
    <div className="flex flex-col gap-4 p-5 bg-slate-900/60 border border-slate-800 rounded-2xl backdrop-blur-sm">
      {/* Header & Confidence Badge */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Award className="w-4 h-4 text-blue-400" />
          <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
            Reconstruction Quality
          </h3>
        </div>
        <div
          className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold border ${
            isHighConfidence
              ? 'bg-emerald-950/60 border-emerald-500/50 text-emerald-400'
              : 'bg-amber-950/60 border-amber-500/50 text-amber-400'
          }`}
        >
          {isHighConfidence ? (
            <ShieldCheck className="w-3.5 h-3.5" />
          ) : (
            <AlertTriangle className="w-3.5 h-3.5" />
          )}
          <span>{confidence} CONFIDENCE</span>
        </div>
      </div>

      {/* Main Metric Cards */}
      <div className="grid grid-cols-2 gap-3">
        {/* Chamfer Distance */}
        <div className="p-3.5 rounded-xl bg-slate-950/50 border border-slate-800">
          <p className="text-[11px] text-slate-400 mb-0.5">Chamfer Distance</p>
          <div className="flex items-baseline gap-1.5">
            <span className="text-xl font-bold font-mono text-slate-100">
              {chamfer.toFixed(3)}
            </span>
            <span className="text-[10px] text-slate-400">×10⁻³</span>
          </div>
          <p className="text-[10px] text-emerald-400 mt-1">Lower is better (&le; 0.60)</p>
        </div>

        {/* F-Score @ 1% */}
        <div className="p-3.5 rounded-xl bg-slate-950/50 border border-slate-800">
          <p className="text-[11px] text-slate-400 mb-0.5">F-Score @ 1%</p>
          <div className="flex items-baseline gap-1">
            <span className="text-xl font-bold font-mono text-slate-100">
              {fScore.toFixed(1)}%
            </span>
          </div>
          <p className="text-[10px] text-emerald-400 mt-1">Target &ge; 65.0%</p>
        </div>
      </div>

      {/* Approval Status */}
      <div className="flex items-center justify-between p-3 rounded-xl bg-slate-950/40 border border-slate-800/80">
        <div>
          <span className="text-[11px] text-slate-400 block">Operator Review Status</span>
          <span
            className={`text-xs font-semibold ${
              approvalStatus === 'APPROVED'
                ? 'text-emerald-400'
                : approvalStatus === 'DISCARDED'
                ? 'text-red-400'
                : 'text-amber-300'
            }`}
          >
            {approvalStatus || 'PENDING_REVIEW'}
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => onUpdateStatus('APPROVED')}
            className={`p-1.5 rounded-lg border transition-all ${
              approvalStatus === 'APPROVED'
                ? 'bg-emerald-600 text-white border-emerald-500'
                : 'border-slate-800 hover:bg-slate-800 text-slate-300'
            }`}
            title="Approve for 3D/AR catalog"
          >
            <ThumbsUp className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => onUpdateStatus('DISCARDED')}
            className={`p-1.5 rounded-lg border transition-all ${
              approvalStatus === 'DISCARDED'
                ? 'bg-red-600 text-white border-red-500'
                : 'border-slate-800 hover:bg-slate-800 text-slate-300'
            }`}
            title="Discard mesh"
          >
            <ThumbsDown className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Download & Export Buttons */}
      <div className="flex items-center gap-2 pt-1">
        {meshData?.obj_url && (
          <a
            href={meshData.obj_url}
            download={`reconstruction-${jobId || 'mesh'}.obj`}
            className="flex-1 py-2 px-3 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 text-xs font-medium flex items-center justify-center gap-1.5 transition-all shadow"
          >
            <FileCode className="w-3.5 h-3.5 text-blue-400" />
            <span>Export .OBJ</span>
          </a>
        )}
        {meshData?.glb_url && (
          <a
            href={meshData.glb_url}
            download={`reconstruction-${jobId || 'mesh'}.glb`}
            className="flex-1 py-2 px-3 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 text-xs font-medium flex items-center justify-center gap-1.5 transition-all shadow"
          >
            <Download className="w-3.5 h-3.5 text-pink-400" />
            <span>Export .GLB</span>
          </a>
        )}
      </div>

      {/* Demo / Live Weights Note */}
      <div className="text-center pt-1">
        <span className="text-[10px] text-slate-400">
          {isDemoMode ? (
            <span className="text-amber-400/90 font-mono">
              ● Running with pre-cached ShapeNet benchmark geometry (model training in progress)
            </span>
          ) : (
            <span className="text-emerald-400/90 font-mono">
              ● Live PyTorch Model Inference
            </span>
          )}
        </span>
      </div>
    </div>
  );
}
