import React from 'react';
import { Award, Download, ThumbsUp, ThumbsDown, ShieldCheck, FileCode, Clock, Cpu, Plus } from 'lucide-react';

export default function MetricsCard({
  jobId,
  qualityReport,
  meshData,
  inferenceTimeSec,
  totalProcessingTimeSec,
  approvalStatus,
  onUpdateStatus,
  onAddToStudio,
}) {
  const actualChamfer = qualityReport?.chamfer_distance;
  const hasGroundTruth = actualChamfer != null;

  return (
    <div className="flex flex-col gap-4 p-5 bg-slate-900/60 border border-slate-800 rounded-2xl backdrop-blur-sm">
      {/* Header & Status Badge */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Award className="w-4 h-4 text-blue-400" />
          <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
            Reconstruction Metrics
          </h3>
        </div>
        <div
          className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold border ${
            hasGroundTruth
              ? 'bg-emerald-950/60 border-emerald-500/50 text-emerald-400'
              : 'bg-slate-900 border-slate-700 text-slate-300'
          }`}
        >
          <ShieldCheck className="w-3.5 h-3.5" />
          <span>{hasGroundTruth ? 'GT EVALUATED' : 'NO 3D GT'}</span>
        </div>
      </div>

      {/* Main Metric Cards: Chamfer Distance, Inference Latency, Total Processing Time */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        {/* 1. Chamfer Distance (only when ground truth exists) */}
        <div className="p-3.5 rounded-xl bg-slate-950/50 border border-slate-800">
          <p className="text-[11px] text-slate-400 mb-0.5">Chamfer Distance</p>
          <div className="flex items-baseline gap-1.5">
            <span
              className={`text-lg font-bold font-mono ${
                hasGroundTruth ? 'text-emerald-400' : 'text-slate-400'
              }`}
            >
              {hasGroundTruth ? actualChamfer.toFixed(6) : 'N/A'}
            </span>
          </div>
          <p className="text-[10px] text-slate-400 mt-1">
            {hasGroundTruth ? 'Computed vs 3D GT' : 'No 3D ground truth'}
          </p>
        </div>

        {/* 2. Inference Latency (model forward pass) */}
        <div className="p-3.5 rounded-xl bg-slate-950/50 border border-slate-800">
          <p className="text-[11px] text-slate-400 mb-0.5 flex items-center gap-1">
            <Cpu className="w-3 h-3 text-blue-400" />
            <span>Inference Latency</span>
          </p>
          <div className="flex items-baseline gap-1">
            <span className="text-lg font-bold font-mono text-slate-100">
              {inferenceTimeSec != null ? `${inferenceTimeSec.toFixed(3)}s` : '—'}
            </span>
          </div>
          <p className="text-[10px] text-blue-400 mt-1">Model forward pass</p>
        </div>

        {/* 3. Total Processing Time (full backend pipeline) */}
        <div className="p-3.5 rounded-xl bg-slate-950/50 border border-slate-800">
          <p className="text-[11px] text-slate-400 mb-0.5 flex items-center gap-1">
            <Clock className="w-3 h-3 text-indigo-400" />
            <span>Total Processing</span>
          </p>
          <div className="flex items-baseline gap-1">
            <span className="text-lg font-bold font-mono text-slate-100">
              {totalProcessingTimeSec != null ? `${totalProcessingTimeSec.toFixed(3)}s` : '—'}
            </span>
          </div>
          <p className="text-[10px] text-indigo-400 mt-1">Full backend pipeline</p>
        </div>
      </div>

      {/* Note on Chamfer Distance */}
      <div className="p-2.5 rounded-xl bg-slate-950/40 border border-slate-800 text-[11px] text-slate-400 leading-relaxed">
        {qualityReport?.note ||
          'No 3D ground-truth point cloud available for this image; Chamfer Distance is not computed.'}
      </div>

      {/* Approval Status */}
      {/* <div className="flex items-center justify-between p-3 rounded-xl bg-slate-950/40 border border-slate-800/80">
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
            title="Approve mesh"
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
      </div> */}

      {/* Download & Export Buttons */}
      <div className="flex flex-wrap items-center gap-2 pt-1">
        {meshData?.glb_url && (
          <a
            href={meshData.glb_url}
            download={`reconstruction-${jobId || 'mesh'}.glb`}
            className="flex-1 min-w-[110px] py-2 px-3 rounded-xl bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium flex items-center justify-center gap-1.5 transition-all shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Export .GLB</span>
          </a>
        )}
        {meshData?.obj_url && (
          <a
            href={meshData.obj_url}
            download={`reconstruction-${jobId || 'mesh'}.obj`}
            className="flex-1 min-w-[110px] py-2 px-3 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 text-xs font-medium flex items-center justify-center gap-1.5 transition-all shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
          >
            <FileCode className="w-3.5 h-3.5 text-blue-400" />
            <span>Export .OBJ</span>
          </a>
        )}
        {onAddToStudio && (meshData?.glb_url || meshData?.obj_url) && (
          <button
            type="button"
            onClick={onAddToStudio}
            className="flex-1 min-w-[120px] py-2 px-3 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center justify-center gap-1.5 transition-all shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Add to Studio</span>
          </button>
        )}
      </div>
    </div>
  );
}
