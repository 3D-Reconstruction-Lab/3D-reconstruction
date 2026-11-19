import React from 'react';
import { X, Network, BookOpen, Layers, CheckCircle } from 'lucide-react';

export default function ArchitectureModal({ isOpen, onClose }) {
  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/80 backdrop-blur-md">
      <div className="relative w-full max-w-3xl max-h-[90vh] overflow-y-auto bg-slate-900 border border-slate-800 rounded-3xl p-6 sm:p-8 shadow-2xl">
        {/* Close Button */}
        <button
          onClick={onClose}
          className="absolute top-5 right-5 p-2 rounded-xl text-slate-400 hover:text-white hover:bg-slate-800 transition-all"
        >
          <X className="w-5 h-5" />
        </button>

        {/* Header */}
        <div className="flex items-center gap-3 mb-6">
          <div className="p-2.5 rounded-2xl bg-blue-600/20 border border-blue-500/30 text-blue-400">
            <Network className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-slate-100">
              Pixel2Mesh Architecture & Training Design
            </h2>
            <p className="text-xs text-slate-400">
              ECCV 2018 — Wang et al. (Single RGB Image to 3D Triangular Mesh)
            </p>
          </div>
        </div>

        {/* Section 1: Coarse-to-fine Progression */}
        <div className="mb-6">
          <h3 className="text-sm font-semibold text-blue-400 uppercase tracking-wider mb-3 flex items-center gap-2">
            <Layers className="w-4 h-4" />
            <span>1. Coarse-to-Fine Mesh Graph Progression</span>
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="p-3.5 rounded-xl bg-slate-950/60 border border-slate-800">
              <span className="text-[10px] font-mono text-blue-400 block mb-1">STAGE 1</span>
              <p className="text-sm font-bold text-slate-200">156 Vertices / 308 Faces</p>
              <p className="text-xs text-slate-400 mt-1">
                Deforms base ellipsoid template into rough bounding volume and general orientation.
              </p>
            </div>
            <div className="p-3.5 rounded-xl bg-slate-950/60 border border-slate-800">
              <span className="text-[10px] font-mono text-purple-400 block mb-1">STAGE 2</span>
              <p className="text-sm font-bold text-slate-200">618 Vertices / 1,232 Faces</p>
              <p className="text-xs text-slate-400 mt-1">
                First mesh unpooling layer subdivides edges; captures macro components (arms, wings).
              </p>
            </div>
            <div className="p-3.5 rounded-xl bg-slate-950/60 border border-slate-800">
              <span className="text-[10px] font-mono text-emerald-400 block mb-1">STAGE 3</span>
              <p className="text-sm font-bold text-slate-200">2,466 Vertices / 4,928 Faces</p>
              <p className="text-xs text-slate-400 mt-1">
                Second unpooling layer adds high-frequency surface details and clean silhouette edges.
              </p>
            </div>
          </div>
        </div>

        {/* Section 2: Multi-scale Feature Projection */}
        <div className="mb-6 p-4 rounded-2xl bg-slate-950/50 border border-slate-800">
          <h3 className="text-sm font-semibold text-slate-200 mb-2">
            Perceptual Feature Pooling (Camera Projection)
          </h3>
          <p className="text-xs text-slate-400 leading-relaxed mb-3">
            Each 3D vertex $(X, Y, Z)$ is projected onto the 2D image plane using camera projection coordinates:
            <br />
            <code className="text-blue-300 font-mono text-[11px] block mt-1 bg-slate-900 p-2 rounded-lg">
              uv = camera_intrinsics @ vertex_xyz; &nbsp; uv = uv[:2] / uv[2]
            </code>
            Bilinear sampling pulls perceptual feature vectors from VGG-16 layers (conv3_3, conv4_3, conv5_3) into vertex feature channels (960 dims).
          </p>
        </div>

        {/* Section 3: Multi-term Loss Function */}
        <div>
          <h3 className="text-sm font-semibold text-blue-400 uppercase tracking-wider mb-3 flex items-center gap-2">
            <BookOpen className="w-4 h-4" />
            <span>2. Multi-Objective Training Loss</span>
          </h3>
          <div className="space-y-2.5">
            <div className="flex items-start gap-2.5 p-3 rounded-xl bg-slate-950/40 border border-slate-800">
              <CheckCircle className="w-4 h-4 text-emerald-400 mt-0.5 flex-shrink-0" />
              <div>
                <p className="text-xs font-semibold text-slate-200">Chamfer Distance Loss ($L_{cd}$)</p>
                <p className="text-[11px] text-slate-400">
                  Measures symmetric bidirectional distance between sampled mesh surface points and ground-truth CAD point cloud.
                </p>
              </div>
            </div>

            <div className="flex items-start gap-2.5 p-3 rounded-xl bg-slate-950/40 border border-slate-800">
              <CheckCircle className="w-4 h-4 text-emerald-400 mt-0.5 flex-shrink-0" />
              <div>
                <p className="text-xs font-semibold text-slate-200">Normal Consistency Loss ($L_{norm}$)</p>
                <p className="text-[11px] text-slate-400">
                  Enforces alignment between predicted mesh face normals and ground-truth surface normals.
                </p>
              </div>
            </div>

            <div className="flex items-start gap-2.5 p-3 rounded-xl bg-slate-950/40 border border-slate-800">
              <CheckCircle className="w-4 h-4 text-emerald-400 mt-0.5 flex-shrink-0" />
              <div>
                <p className="text-xs font-semibold text-slate-200">Laplacian Smoothness ($L_{lap}$)</p>
                <p className="text-[11px] text-slate-400">
                  Regularizes vertex displacements using the graph Laplacian operator to prevent mesh flying vertices and self-intersections.
                </p>
              </div>
            </div>

            <div className="flex items-start gap-2.5 p-3 rounded-xl bg-slate-950/40 border border-slate-800">
              <CheckCircle className="w-4 h-4 text-emerald-400 mt-0.5 flex-shrink-0" />
              <div>
                <p className="text-xs font-semibold text-slate-200">Edge Length Regularization ($L_{edge}$)</p>
                <p className="text-[11px] text-slate-400">
                  Penalizes degenerate stretched or collapsed triangular edges.
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="mt-6 pt-4 border-t border-slate-800 flex justify-end">
          <button
            onClick={onClose}
            className="px-5 py-2 rounded-xl bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold transition-all"
          >
            Got it
          </button>
        </div>
      </div>
    </div>
  );
}
