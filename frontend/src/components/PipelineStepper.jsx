import React from 'react';
import { Layers, ArrowRight, CheckCircle2, Cpu } from 'lucide-react';

export default function PipelineStepper({ activeStage = 3, isProcessing = false }) {
  const stages = [
    {
      num: 1,
      title: 'VGG-16 Encoder',
      detail: 'Multi-scale feature maps',
      badge: '960 channels',
    },
    {
      num: 2,
      title: 'Stage 1 (Coarse)',
      detail: 'Ellipsoid deformation',
      badge: '156 vertices',
    },
    {
      num: 3,
      title: 'Stage 2 (Mid-Level)',
      detail: 'Mesh unpooling & GCN',
      badge: '618 vertices',
    },
    {
      num: 4,
      title: 'Stage 3 (Fine)',
      detail: 'Surface detail & normals',
      badge: '2,466 vertices',
    },
  ];

  return (
    <div className="p-4 rounded-2xl bg-slate-900/60 border border-slate-800 backdrop-blur-sm">
      <div className="flex items-center justify-between mb-3">
        <span className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-1.5">
          <Layers className="w-3.5 h-3.5 text-blue-400" />
          <span>Coarse-to-Fine Pipeline</span>
        </span>
        <span className="text-[11px] text-slate-400">
          Pixel2Mesh ECCV 2018
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-4 gap-2">
        {stages.map((st, i) => {
          const isDone = !isProcessing || activeStage >= st.num;
          return (
            <div
              key={st.num}
              className={`p-2.5 rounded-xl border transition-all ${
                isDone
                  ? 'border-blue-500/30 bg-blue-950/20 text-slate-200'
                  : 'border-slate-800 bg-slate-950/40 text-slate-400'
              }`}
            >
              <div className="flex items-center justify-between mb-1">
                <span className="text-[10px] font-bold uppercase tracking-wider text-blue-400">
                  Step 0{st.num}
                </span>
                <CheckCircle2 className="w-3.5 h-3.5 text-blue-400" />
              </div>
              <p className="text-xs font-semibold text-slate-200 truncate">{st.title}</p>
              <p className="text-[10px] text-slate-400 truncate mb-1.5">{st.detail}</p>
              <span className="inline-block px-1.5 py-0.5 rounded bg-slate-800 text-[10px] font-mono text-blue-300">
                {st.badge}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
