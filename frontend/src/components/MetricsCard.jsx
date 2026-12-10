import React from 'react';
import { Award, Download, ShieldCheck, FileCode, Clock, Cpu, Plus } from 'lucide-react';
import PanelHeader from './ui/PanelHeader';
import StatRow from './ui/StatRow';

export default function MetricsCard({
  jobId,
  qualityReport,
  meshData,
  inferenceTimeSec,
  totalProcessingTimeSec,
  onAddToStudio,
}) {
  const actualChamfer = qualityReport?.chamfer_distance;
  const hasGroundTruth = actualChamfer != null;

  return (
    <div className="flex flex-col bg-[var(--bg-panel)] border border-[var(--border)] rounded-[var(--radius)] overflow-hidden">
      <PanelHeader
        title="Reconstruction metrics"
        icon={Award}
        right={
          <span
            className={`inline-flex items-center gap-1 px-1.5 h-[18px] rounded-[var(--radius)] text-[10px] font-medium border ${
              hasGroundTruth
                ? 'bg-[#23331e] border-[#88c043] text-[#88c043]'
                : 'bg-[var(--bg-input)] border-[var(--border)] text-[var(--text-muted)]'
            }`}
          >
            <ShieldCheck className="w-3 h-3" />
            <span>{hasGroundTruth ? 'GT evaluated' : 'No 3D GT'}</span>
          </span>
        }
      />

      <div className="p-2.5 flex flex-col gap-2">
        <div className="rounded-[var(--radius)] bg-[var(--bg-input)] border border-[var(--border)] overflow-hidden">
          <StatRow
            label="Chamfer distance"
            value={hasGroundTruth ? actualChamfer.toFixed(6) : 'N/A'}
            valueClassName={hasGroundTruth ? 'text-[#88c043]' : 'text-[var(--text-muted)]'}
          />
          <StatRow
            icon={Cpu}
            label="Inference latency"
            value={inferenceTimeSec != null ? `${inferenceTimeSec.toFixed(3)}s` : '—'}
          />
          <StatRow
            icon={Clock}
            label="Total processing"
            value={totalProcessingTimeSec != null ? `${totalProcessingTimeSec.toFixed(3)}s` : '—'}
          />
        </div>

        <p className="text-[11px] text-[var(--text-muted)] px-1 leading-snug">
          {qualityReport?.note ||
            'No 3D ground-truth point cloud available for this image; Chamfer distance is not computed.'}
        </p>

        {/* Download & Export Buttons */}
        <div className="flex flex-wrap items-center gap-1.5">
          {meshData?.glb_url && (
            <a
              href={meshData.glb_url}
              download={`reconstruction-${jobId || 'mesh'}.glb`}
              className="flex-1 min-w-[100px] h-[26px] px-2.5 rounded-[var(--radius)] bg-[var(--accent)] hover:bg-[var(--accent-hover)] text-white text-[11px] font-medium flex items-center justify-center gap-1.5 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[var(--accent)]"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export .GLB</span>
            </a>
          )}
          {meshData?.obj_url && (
            <a
              href={meshData.obj_url}
              download={`reconstruction-${jobId || 'mesh'}.obj`}
              className="flex-1 min-w-[100px] h-[26px] px-2.5 rounded-[var(--radius)] bg-[var(--bg-hover)] hover:bg-[#3d3d3d] border border-[var(--border)] text-[var(--text)] text-[11px] font-medium flex items-center justify-center gap-1.5 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[var(--accent)]"
            >
              <FileCode className="w-3.5 h-3.5 text-[var(--accent)]" />
              <span>Export .OBJ</span>
            </a>
          )}
          {onAddToStudio && (meshData?.glb_url || meshData?.obj_url) && (
            <button
              type="button"
              onClick={onAddToStudio}
              className="flex-1 min-w-[110px] h-[26px] px-2.5 rounded-[var(--radius)] bg-[var(--accent)] hover:bg-[var(--accent-hover)] text-white text-[11px] font-medium flex items-center justify-center gap-1.5 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[var(--accent)]"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>Add to Studio</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
