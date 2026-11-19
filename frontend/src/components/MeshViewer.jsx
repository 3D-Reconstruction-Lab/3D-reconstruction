import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { RotateCw, Eye, Grid, Maximize2, RefreshCw, Box } from 'lucide-react';

export default function MeshViewer({ objUrl, vertexCount = 2466, faceCount = 4928, category = 'Object' }) {
  const containerRef = useRef(null);
  const [wireframe, setWireframe] = useState(false);
  const [renderMode, setRenderMode] = useState('shaded'); // 'shaded', 'normal', 'clay'
  const [autoRotate, setAutoRotate] = useState(true);
  const [showGrid, setShowGrid] = useState(true);
  const [loadingMesh, setLoadingMesh] = useState(false);

  // Three.js instance references
  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const rendererRef = useRef(null);
  const controlsRef = useRef(null);
  const currentMeshGroupRef = useRef(null);
  const gridHelperRef = useRef(null);
  const materialsRef = useRef({});

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    // 1. Scene setup
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0a0f1d);
    sceneRef.current = scene;

    // 2. Camera setup
    const camera = new THREE.PerspectiveCamera(
      45,
      container.clientWidth / container.clientHeight,
      0.1,
      1000
    );
    camera.position.set(2.0, 1.6, 2.5);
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

    // 4. Orbit Controls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.autoRotate = autoRotate;
    controls.autoRotateSpeed = 2.0;
    controls.maxPolarAngle = Math.PI / 2 + 0.1; // Don't flip under ground
    controlsRef.current = controls;

    // 5. Lighting
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.9);
    scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0x60a5fa, 1.8); // Cool blue accent
    dirLight1.position.set(5, 10, 7);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0xf472b6, 0.8); // Warm rim light
    dirLight2.position.set(-5, -2, -5);
    scene.add(dirLight2);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.2);
    keyLight.position.set(0, 8, -4);
    scene.add(keyLight);

    // 6. Ground Grid & Shadow plane
    const gridHelper = new THREE.GridHelper(4, 20, 0x3b82f6, 0x1e293b);
    gridHelper.position.y = -0.75;
    scene.add(gridHelper);
    gridHelperRef.current = gridHelper;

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

    // Resize handler
    const handleResize = () => {
      if (!container || !renderer || !camera) return;
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    };
    window.addEventListener('resize', handleResize);

    // Key shortcut: 'R' to reset camera, 'W' to toggle wireframe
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

  // Update autoRotate when state changes
  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = autoRotate;
    }
  }, [autoRotate]);

  // Update grid visibility
  useEffect(() => {
    if (gridHelperRef.current) {
      gridHelperRef.current.visible = showGrid;
    }
  }, [showGrid]);

  // Load and swap OBJ whenever objUrl changes
  useEffect(() => {
    if (!objUrl || !sceneRef.current) return;
    setLoadingMesh(true);

    const loader = new OBJLoader();
    loader.load(
      objUrl,
      (obj) => {
        // Remove previous mesh
        if (currentMeshGroupRef.current) {
          sceneRef.current.remove(currentMeshGroupRef.current);
        }

        // Compute bounding box and center the mesh
        const bbox = new THREE.Box3().setFromObject(obj);
        const center = bbox.getCenter(new THREE.Vector3());
        const size = bbox.getSize(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z);
        const scale = 1.3 / (maxDim || 1);

        obj.position.sub(center.multiplyScalar(scale));
        obj.scale.set(scale, scale, scale);

        // Compute normals and apply material
        obj.traverse((child) => {
          if (child.isMesh) {
            child.geometry.computeVertexNormals();
            child.castShadow = true;
            child.receiveShadow = true;
            applyMeshMaterial(child, renderMode, wireframe);
          }
        });

        sceneRef.current.add(obj);
        currentMeshGroupRef.current = obj;
        setLoadingMesh(false);
      },
      undefined,
      (error) => {
        console.error('Failed to load OBJ:', error);
        setLoadingMesh(false);
      }
    );
  }, [objUrl]);

  // Helper to reapply materials on toggle
  const applyMeshMaterial = (mesh, mode, isWireframe) => {
    let mat;
    if (mode === 'normal') {
      mat = new THREE.MeshNormalMaterial({ wireframe: isWireframe });
    } else if (mode === 'clay') {
      mat = new THREE.MeshStandardMaterial({
        color: 0xe2e8f0,
        roughness: 0.6,
        metalness: 0.1,
        wireframe: isWireframe,
      });
    } else {
      // Default Shaded Metallic Blue
      mat = new THREE.MeshStandardMaterial({
        color: 0x3b82f6,
        roughness: 0.35,
        metalness: 0.65,
        wireframe: isWireframe,
      });
    }
    mesh.material = mat;
  };

  // Reapply material when wireframe or renderMode changes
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
      cameraRef.current.position.set(2.0, 1.6, 2.5);
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
  };

  return (
    <div className="relative w-full h-[480px] lg:h-[540px] rounded-2xl overflow-hidden border border-slate-800 bg-slate-950 shadow-2xl flex flex-col">
      {/* 3D Canvas Container */}
      <div ref={containerRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

      {/* Loading Overlay */}
      {loadingMesh && (
        <div className="absolute inset-0 bg-slate-950/70 backdrop-blur-sm flex flex-col items-center justify-center gap-3 z-20">
          <RefreshCw className="w-8 h-8 text-blue-500 animate-spin" />
          <p className="text-sm font-medium text-slate-300">Rendering 3D Mesh Geometry...</p>
        </div>
      )}

      {/* Top Floating Badge: Category & Mesh Stats */}
      <div className="absolute top-4 left-4 z-10 flex flex-wrap items-center gap-2">
        <div className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-slate-900/90 border border-slate-700/80 backdrop-blur-md shadow-lg text-xs font-medium text-slate-200">
          <Box className="w-3.5 h-3.5 text-blue-400" />
          <span>{category.toUpperCase()} MESH</span>
        </div>
        <div className="px-2.5 py-1.5 rounded-lg bg-slate-900/80 border border-slate-800 backdrop-blur-md text-xs font-mono text-slate-400">
          <span className="text-blue-400 font-semibold">{vertexCount.toLocaleString()}</span> verts / <span className="text-slate-200">{faceCount.toLocaleString()}</span> faces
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
            onClick={() => setRenderMode('shaded')}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
              renderMode === 'shaded' ? 'bg-slate-700 text-blue-300' : 'text-slate-400 hover:bg-slate-800'
            }`}
          >
            Shaded
          </button>
          <button
            onClick={() => setRenderMode('normal')}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
              renderMode === 'normal' ? 'bg-slate-700 text-pink-300' : 'text-slate-400 hover:bg-slate-800'
            }`}
          >
            Normals
          </button>
          <button
            onClick={() => setRenderMode('clay')}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
              renderMode === 'clay' ? 'bg-slate-700 text-slate-100' : 'text-slate-400 hover:bg-slate-800'
            }`}
          >
            Clay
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
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-200 hover:bg-slate-800 transition-all text-xs flex items-center gap-1"
            title="Reset Camera (R)"
          >
            <Maximize2 className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
