import React from 'react';
import { Award, Download, Check, AlertTriangle, ThumbsUp, ThumbsDown, ShieldCheck, FileCode, CheckCircle2 } from 'lucide-react';

export default function MetricsCard({
  jobId,
  qualityReport,
  meshData,
  inferenceTimeSec,
  isDemoMode,
  approvalStatus,
  onUpdateStatus,
}) {
  const sampleGtCd = qualityReport?.sample_gt_cd;
  const benchmarkCd = qualityReport?.benchmark_val_cd ?? 0.000532;
  const isPresetSample = sampleGtCd != null;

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
        <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold border bg-emerald-950/60 border-emerald-500/50 text-emerald-400">
          <ShieldCheck className="w-3.5 h-3.5" />
          <span>{isPresetSample ? 'SHAPENET TEST SAMPLE' : 'NOVEL UPLOAD'}</span>
        </div>
      </div>

      {/* Main Metric Cards */}
      <div className="grid grid-cols-2 gap-3">
        {/* Chamfer Distance (Ground truth for presets, benchmark for uploads) */}
        <div className="p-3.5 rounded-xl bg-slate-950/50 border border-slate-800">
          <p className="text-[11px] text-slate-400 mb-0.5">
            {isPresetSample ? 'Sample GT Chamfer Dist' : 'Best Val Chamfer Dist'}
          </p>
          <div className="flex items-baseline gap-1.5">
            <span className="text-xl font-bold font-mono text-emerald-400">
              {(isPresetSample ? sampleGtCd : benchmarkCd).toFixed(6)}
            </span>
          </div>
          <p className="text-[10px] text-slate-400 mt-1">
            {isPresetSample ? 'Evaluated vs 3D CAD Ground Truth' : 'ShapeNet Held-Out (Epoch 19)'}
          </p>
        </div>

        {/* Inference Latency */}
        <div className="p-3.5 rounded-xl bg-slate-950/50 border border-slate-800">
          <p className="text-[11px] text-slate-400 mb-0.5">Inference Latency</p>
          <div className="flex items-baseline gap-1">
            <span className="text-xl font-bold font-mono text-slate-100">
              {inferenceTimeSec ? `${inferenceTimeSec}s` : '< 2s'}
            </span>
          </div>
          <p className="text-[10px] text-blue-400 mt-1">2,466 Verts / 4,928 Faces</p>
        </div>
      </div>

      {/* Note on Chamfer Distance */}
      <div className="p-2.5 rounded-xl bg-slate-950/40 border border-slate-800 text-[11px] text-slate-400 leading-relaxed">
        {qualityReport?.note ||
          'Trained on ShapeNet (airplane, car, chair). Single-image inputs without 3D CAD ground truth do not have per-instance Chamfer distance.'}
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
      </div>

      {/* Download & Export Buttons */}
      <div className="flex items-center gap-2 pt-1">
        {meshData?.glb_url && (
          <a
            href={meshData.glb_url}
            download={`reconstruction-${jobId || 'mesh'}.glb`}
            className="flex-1 py-2 px-3 rounded-xl bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium flex items-center justify-center gap-1.5 transition-all shadow"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Export .GLB</span>
          </a>
        )}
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
      </div>
    </div>
  );
}
