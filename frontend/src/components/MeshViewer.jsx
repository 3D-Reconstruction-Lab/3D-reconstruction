import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { RotateCw, Eye, Grid, Maximize2, RefreshCw, Box } from 'lucide-react';

export default function MeshViewer({
  glbUrl,
  objUrl,
  referenceGlbUrl,
  referenceObjUrl,
  vertexCount = 2466,
  faceCount = 4928,
  category = 'Object',
  stageLabel = null,
}) {
  const containerRef = useRef(null);
  const [wireframe, setWireframe] = useState(false);
  const [renderMode, setRenderMode] = useState('clay'); // 'clay', 'shaded', 'flat', 'normal'
  const [autoRotate, setAutoRotate] = useState(true);
  const [showGrid, setShowGrid] = useState(true);
  const [loadingMesh, setLoadingMesh] = useState(false);

  // Three.js references
  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const rendererRef = useRef(null);
  const controlsRef = useRef(null);
  const currentMeshGroupRef = useRef(null);
  const gridHelperRef = useRef(null);
  const normalizationRef = useRef({ key: null, transform: null });
  const renderModeRef = useRef(renderMode);
  const wireframeRef = useRef(wireframe);

  useEffect(() => {
    renderModeRef.current = renderMode;
    wireframeRef.current = wireframe;
  }, [renderMode, wireframe]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    // 1. Scene setup: Light neutral studio backdrop (#e2e8f0)
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xe2e8f0);
    sceneRef.current = scene;

    // 2. Camera setup
    const camera = new THREE.PerspectiveCamera(
      45,
      container.clientWidth / container.clientHeight,
      0.1,
      1000
    );
    camera.position.set(1.6, 1.3, 2.0);
    cameraRef.current = camera;

    // 3. Renderer setup
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    rendererRef.current = renderer;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    // 4. Orbit Controls (centered on grounded object target)
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.autoRotate = autoRotate;
    controls.autoRotateSpeed = 2.0;
    controls.target.set(0, 0.45, 0);
    controls.maxPolarAngle = Math.PI / 2 + 0.05; // Keep on or above floor
    controlsRef.current = controls;

    // 5. Studio Lighting
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.85);
    scene.add(ambientLight);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.2);
    keyLight.position.set(4, 7, 5);
    keyLight.castShadow = true;
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0x94a3b8, 0.5);
    fillLight.position.set(-4, 3, -3);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0xffffff, 0.4);
    rimLight.position.set(0, 5, -5);
    scene.add(rimLight);

    // 6. Floor plane and soft faded grid (sits at y = 0)
    const gridHelper = new THREE.GridHelper(4, 20, 0x94a3b8, 0xcfd8dc);
    gridHelper.position.y = 0;
    scene.add(gridHelper);
    gridHelperRef.current = gridHelper;

    // Soft circular ground shadow receiver disk
    const shadowGeo = new THREE.CircleGeometry(1.5, 32);
    const shadowMat = new THREE.MeshBasicMaterial({
      color: 0x94a3b8,
      transparent: true,
      opacity: 0.25,
      depthWrite: false,
    });
    const shadowMesh = new THREE.Mesh(shadowGeo, shadowMat);
    shadowMesh.rotation.x = -Math.PI / 2;
    shadowMesh.position.y = -0.001;
    scene.add(shadowMesh);

    // Animation Loop
    let animationFrameId;
    const animate = () => {
      animationFrameId = requestAnimationFrame(animate);
      if (controlsRef.current) {
        controlsRef.current.update();
      }
      renderer.render(scene, camera);
    };
    animate();

    const handleResize = () => {
      if (!container || !renderer || !camera) return;
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    };
    window.addEventListener('resize', handleResize);

    const handleKeyDown = (e) => {
      if (e.key === 'r' || e.key === 'R') {
        resetCamera();
      } else if (e.key === 'w' || e.key === 'W') {
        setWireframe((prev) => !prev);
      }
    };
    window.addEventListener('keydown', handleKeyDown);

    return () => {
      cancelAnimationFrame(animationFrameId);
      window.removeEventListener('resize', handleResize);
      window.removeEventListener('keydown', handleKeyDown);
      renderer.dispose();
      if (container && renderer.domElement) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = autoRotate;
    }
  }, [autoRotate]);

  useEffect(() => {
    if (gridHelperRef.current) {
      gridHelperRef.current.visible = showGrid;
    }
  }, [showGrid]);

  const applyMeshMaterial = (mesh, mode, isWireframe) => {
    let mat;
    if (mode === 'normal') {
      mat = new THREE.MeshNormalMaterial({
        wireframe: isWireframe,
        flatShading: false,
        side: THREE.DoubleSide,
      });
    } else if (mode === 'shaded') {
      mat = new THREE.MeshStandardMaterial({
        color: 0x3b82f6,
        roughness: 0.35,
        metalness: 0.45,
        flatShading: false,
        wireframe: isWireframe,
        side: THREE.DoubleSide,
      });
    } else if (mode === 'flat') {
      mat = new THREE.MeshStandardMaterial({
        color: 0xd8d4cc,
        roughness: 0.85,
        metalness: 0.0,
        flatShading: true,
        wireframe: isWireframe,
        side: THREE.DoubleSide,
      });
    } else {
      // Default: Clean Clay Material on light backdrop
      mat = new THREE.MeshStandardMaterial({
        color: 0xd8d4cc,
        roughness: 0.85,
        metalness: 0.0,
        flatShading: false,
        wireframe: isWireframe,
        side: THREE.DoubleSide,
      });
    }
    mesh.material = mat;
  };

  const computeNormalizationTransform = (object3D) => {
    const bbox = new THREE.Box3().setFromObject(object3D);
    const size = bbox.getSize(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z);
    const scale = 1.5 / (maxDim || 1);
    const scaledMinY = bbox.min.y * scale;
    const center = bbox.getCenter(new THREE.Vector3()).multiplyScalar(scale);
    return {
      scale,
      position: new THREE.Vector3(-center.x, -scaledMinY, -center.z),
    };
  };

  const applyTransformAndMount = (object3D, transform) => {
    if (currentMeshGroupRef.current && sceneRef.current) {
      sceneRef.current.remove(currentMeshGroupRef.current);
    }

    // 1. Recompute smooth vertex normals on indexed geometry
    object3D.traverse((child) => {
      if (child.isMesh && child.geometry) {
        child.geometry.deleteAttribute('normal');
        child.geometry.computeVertexNormals();
        child.castShadow = true;
        child.receiveShadow = true;
        applyMeshMaterial(child, renderModeRef.current, wireframeRef.current);
      }
    });

    // 2. Apply shared Stage 3 normalization scale & grounded position
    object3D.scale.set(transform.scale, transform.scale, transform.scale);
    object3D.position.copy(transform.position);

    sceneRef.current.add(object3D);
    currentMeshGroupRef.current = object3D;
    setLoadingMesh(false);
  };

  const loadModelObject = (primaryGlb, primaryObj) =>
    new Promise((resolve, reject) => {
      if (primaryGlb) {
        const loader = new GLTFLoader();
        loader.load(
          primaryGlb,
          (gltf) => resolve(gltf.scene),
          undefined,
          (err) => {
            console.warn('GLTFLoader error, falling back to OBJLoader:', err);
            if (primaryObj) {
              const objLoader = new OBJLoader();
              objLoader.load(primaryObj, resolve, undefined, reject);
            } else {
              reject(err);
            }
          }
        );
      } else if (primaryObj) {
        const objLoader = new OBJLoader();
        objLoader.load(primaryObj, resolve, undefined, reject);
      } else {
        reject(new Error('No mesh URL provided'));
      }
    });

  // Load mesh whenever glbUrl, objUrl, or reference URLs change
  useEffect(() => {
    if (!sceneRef.current || (!glbUrl && !objUrl)) return;

    let cancelled = false;
    const refGlb = referenceGlbUrl || glbUrl;
    const refObj = referenceObjUrl || objUrl;
    const refKey = `${refGlb || ''}|${refObj || ''}`;

    setLoadingMesh(true);

    const run = async () => {
      try {
        const loadedObj = await loadModelObject(glbUrl, objUrl);
        if (cancelled) return;

        let transform =
          normalizationRef.current.key === refKey
            ? normalizationRef.current.transform
            : null;

        if (!transform) {
          const isReferenceMesh = glbUrl === refGlb && objUrl === refObj;
          if (isReferenceMesh) {
            transform = computeNormalizationTransform(loadedObj);
          } else {
            const refLoaded = await loadModelObject(refGlb, refObj);
            if (cancelled) return;
            transform = computeNormalizationTransform(refLoaded);
          }
          normalizationRef.current = { key: refKey, transform };
        }

        applyTransformAndMount(loadedObj, transform);
      } catch (err) {
        if (!cancelled) {
          console.error('Failed to load mesh:', err);
          setLoadingMesh(false);
        }
      }
    };

    run();
    return () => {
      cancelled = true;
    };
  }, [glbUrl, objUrl, referenceGlbUrl, referenceObjUrl]);

  // Reapply material on state changes
  useEffect(() => {
    if (currentMeshGroupRef.current) {
      currentMeshGroupRef.current.traverse((child) => {
        if (child.isMesh) {
          applyMeshMaterial(child, renderMode, wireframe);
        }
      });
    }
  }, [wireframe, renderMode]);

  const resetCamera = () => {
    if (cameraRef.current && controlsRef.current) {
      cameraRef.current.position.set(1.6, 1.3, 2.0);
      controlsRef.current.target.set(0, 0.45, 0);
      controlsRef.current.update();
    }
  };

  return (
    <div className="relative w-full h-[480px] lg:h-[540px] rounded-2xl overflow-hidden border border-slate-700/60 bg-slate-200 shadow-2xl flex flex-col">
      {/* 3D Canvas Container */}
      <div ref={containerRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

      {/* Loading Overlay */}
      {loadingMesh && (
        <div className="absolute inset-0 bg-slate-900/60 backdrop-blur-sm flex flex-col items-center justify-center gap-3 z-20">
          <RefreshCw className="w-8 h-8 text-blue-500 animate-spin" />
          <p className="text-sm font-medium text-slate-100">Rendering 3D Mesh Geometry...</p>
        </div>
      )}

      {/* Top Floating Badge: Category & Mesh Stats */}
      <div className="absolute top-4 left-4 z-10 flex flex-wrap items-center gap-2">
        <div className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-slate-900/90 border border-slate-700/80 backdrop-blur-md shadow-lg text-xs font-medium text-slate-100">
          <Box className="w-3.5 h-3.5 text-blue-400" />
          <span>{category.toUpperCase()} MESH</span>
          {stageLabel && (
            <span className="px-1.5 py-0.5 rounded bg-blue-950 border border-blue-700/70 text-[10px] font-mono text-blue-300">
              {stageLabel}
            </span>
          )}
        </div>
        <div className="px-2.5 py-1.5 rounded-lg bg-slate-900/85 border border-slate-700/80 backdrop-blur-md text-xs font-mono text-slate-300">
          <span className="text-blue-400 font-semibold">{vertexCount.toLocaleString()}</span> verts / <span className="text-slate-100">{faceCount.toLocaleString()}</span> faces
        </div>
      </div>

      {/* Bottom Floating Control Bar */}
      <div className="absolute bottom-4 left-4 right-4 z-10 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        {/* Left Toolbar */}
        <div className="flex items-center gap-1.5 p-1.5 rounded-xl bg-slate-900/90 border border-slate-700/80 backdrop-blur-md shadow-xl pointer-events-auto">
          {/* Wireframe toggle */}
          <button
            onClick={() => setWireframe(!wireframe)}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all flex items-center gap-1.5 ${
              wireframe
                ? 'bg-blue-600 text-white shadow-md'
                : 'text-slate-300 hover:bg-slate-800'
            }`}
            title="Toggle Wireframe (W)"
          >
            <Eye className="w-3.5 h-3.5" />
            <span>Wireframe</span>
          </button>

          {/* Render Mode Selectors */}
          <button
            onClick={() => setRenderMode('clay')}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
              renderMode === 'clay' ? 'bg-slate-700 text-amber-200 font-semibold' : 'text-slate-400 hover:bg-slate-800'
            }`}
          >
            Clay
          </button>
          <button
            onClick={() => setRenderMode('shaded')}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
              renderMode === 'shaded' ? 'bg-slate-700 text-blue-300 font-semibold' : 'text-slate-400 hover:bg-slate-800'
            }`}
          >
            Shaded
          </button>
          <button
            onClick={() => setRenderMode('flat')}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
              renderMode === 'flat' ? 'bg-slate-700 text-cyan-300 font-semibold' : 'text-slate-400 hover:bg-slate-800'
            }`}
          >
            Flat
          </button>
          <button
            onClick={() => setRenderMode('normal')}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
              renderMode === 'normal' ? 'bg-slate-700 text-pink-300 font-semibold' : 'text-slate-400 hover:bg-slate-800'
            }`}
          >
            Normals
          </button>
        </div>

        {/* Right Toolbar */}
        <div className="flex items-center gap-1.5 p-1.5 rounded-xl bg-slate-900/90 border border-slate-700/80 backdrop-blur-md shadow-xl pointer-events-auto">
          {/* Auto Rotate */}
          <button
            onClick={() => setAutoRotate(!autoRotate)}
            className={`p-1.5 rounded-lg text-xs transition-all ${
              autoRotate ? 'text-blue-400 bg-blue-950/60' : 'text-slate-400 hover:bg-slate-800'
            }`}
            title="Toggle Auto-Rotate"
          >
            <RotateCw className="w-4 h-4" />
          </button>

          {/* Grid Toggle */}
          <button
            onClick={() => setShowGrid(!showGrid)}
            className={`p-1.5 rounded-lg text-xs transition-all ${
              showGrid ? 'text-blue-400 bg-blue-950/60' : 'text-slate-400 hover:bg-slate-800'
            }`}
            title="Toggle Grid Helper"
          >
            <Grid className="w-4 h-4" />
          </button>

          {/* Reset Camera */}
          <button
            onClick={resetCamera}
            className="p-1.5 rounded-lg text-slate-300 hover:text-white hover:bg-slate-800 transition-all text-xs flex items-center gap-1"
            title="Reset Camera (R)"
          >
            <Maximize2 className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
