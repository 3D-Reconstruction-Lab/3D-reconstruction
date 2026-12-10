import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { RotateCw, Eye, Grid, Maximize2, RefreshCw, Box } from 'lucide-react';
import SegmentedControl from './ui/SegmentedControl';
import IconButton from './ui/IconButton';
import { fixConsistentWinding } from '../lib/meshUtils';
import {
  animateMeshArrival,
  buildStageMorphMapping,
  applyMorphBlend,
} from '../hooks/useMeshMorph';

export default function MeshViewer({
  glbUrl,
  objUrl,
  referenceGlbUrl,
  referenceObjUrl,
  vertexCount = 2466,
  faceCount = 4928,
  category = 'Object',
  stageLabel = null,
  stageProgress = null,
  stageMeshes = null,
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
  const lastJobRefKey = useRef(null);
  const arrivalCleanupRef = useRef(null);
  const stageCacheRef = useRef({ jobKey: null, stages: new Map(), mappings: new Map() });
  const renderModeRef = useRef(renderMode);
  const wireframeRef = useRef(wireframe);

  useEffect(() => {
    renderModeRef.current = renderMode;
    wireframeRef.current = wireframe;
  }, [renderMode, wireframe]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    // 1. Scene setup: Dark Blender viewport backdrop (#3d3d3d)
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x3d3d3d);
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

    // 6. Floor plane and dark grid (sits at y = 0, matching Studio)
    const gridHelper = new THREE.GridHelper(4, 20, 0x1a1a1a, 0x2a2a2a);
    gridHelper.position.y = 0;
    scene.add(gridHelper);
    gridHelperRef.current = gridHelper;

    // Soft circular ground shadow receiver disk
    const shadowGeo = new THREE.CircleGeometry(1.5, 32);
    const shadowMat = new THREE.MeshBasicMaterial({
      color: 0x1a1a1a,
      transparent: true,
      opacity: 0.35,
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
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w > 0 && h > 0) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    };
    const resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(container);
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
      resizeObserver.disconnect();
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

  const applyTransformAndMount = (object3D, transform, animateArrival = false) => {
    if (arrivalCleanupRef.current) {
      arrivalCleanupRef.current();
      arrivalCleanupRef.current = null;
    }
    if (currentMeshGroupRef.current && sceneRef.current) {
      sceneRef.current.remove(currentMeshGroupRef.current);
    }

    // 1. Fix face winding & recompute smooth vertex normals on indexed geometry
    object3D.traverse((child) => {
      if (child.isMesh && child.geometry) {
        fixConsistentWinding(child.geometry);
        child.geometry.deleteAttribute('normal');
        child.geometry.computeVertexNormals();
        child.castShadow = true;
        child.receiveShadow = true;
        applyMeshMaterial(child, renderModeRef.current, wireframeRef.current);
      }
    });

    // 2. Apply shared Stage 3 normalization scale & grounded position
    object3D.position.copy(transform.position);
    if (animateArrival) {
      arrivalCleanupRef.current = animateMeshArrival(object3D, transform.scale, 300, 0.82);
    } else {
      object3D.scale.set(transform.scale, transform.scale, transform.scale);
    }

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

        const isNewJob = lastJobRefKey.current !== refKey;
        lastJobRefKey.current = refKey;
        applyTransformAndMount(loadedObj, transform, isNewJob);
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

  // Morph between stage meshes when stageProgress is fractional (scrubbing / animating)
  useEffect(() => {
    if (stageProgress == null || !Array.isArray(stageMeshes) || stageMeshes.length < 2) return;
    if (!sceneRef.current || !currentMeshGroupRef.current) return;

    const refKey = `${referenceGlbUrl || glbUrl || ''}|${referenceObjUrl || objUrl || ''}`;
    if (stageCacheRef.current.jobKey !== refKey) {
      stageCacheRef.current = { jobKey: refKey, stages: new Map(), mappings: new Map() };
    }

    const lowStage = Math.max(1, Math.min(3, Math.floor(stageProgress)));
    const highStage = Math.max(1, Math.min(3, Math.ceil(stageProgress)));
    const t = stageProgress - lowStage;
    if (lowStage === highStage || t < 1e-3 || t > 1 - 1e-3) return;

    let cancelled = false;
    const ensureStageGeo = async (stageNum) => {
      if (stageCacheRef.current.stages.has(stageNum)) {
        return stageCacheRef.current.stages.get(stageNum);
      }
      const meta = stageMeshes.find((m) => m.stage === stageNum);
      if (!meta || (!meta.glb_url && !meta.obj_url)) return null;
      const obj = await loadModelObject(meta.glb_url, meta.obj_url);
      let foundGeo = null;
      obj.traverse((c) => {
        if (c.isMesh && c.geometry && !foundGeo) {
          fixConsistentWinding(c.geometry);
          foundGeo = c.geometry;
        }
      });
      if (foundGeo) {
        stageCacheRef.current.stages.set(stageNum, foundGeo);
      }
      return foundGeo;
    };

    const runMorph = async () => {
      const [coarseGeo, fineGeo] = await Promise.all([
        ensureStageGeo(lowStage),
        ensureStageGeo(highStage),
      ]);
      if (cancelled || !coarseGeo || !fineGeo || !currentMeshGroupRef.current) return;

      const mapKey = `${lowStage}->${highStage}`;
      let mapping = stageCacheRef.current.mappings.get(mapKey);
      if (!mapping) {
        mapping = buildStageMorphMapping(coarseGeo, fineGeo);
        if (mapping) stageCacheRef.current.mappings.set(mapKey, mapping);
      }
      if (!mapping) return;

      currentMeshGroupRef.current.traverse((child) => {
        if (
          child.isMesh &&
          child.geometry &&
          child.geometry.attributes?.position?.count === mapping.nearestIdx.length
        ) {
          applyMorphBlend(child.geometry, mapping, t);
        }
      });
    };

    runMorph();
    return () => {
      cancelled = true;
    };
  }, [stageProgress, stageMeshes, glbUrl, objUrl, referenceGlbUrl, referenceObjUrl]);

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

  const prettyCategory =
    category && category.length > 0
      ? category.charAt(0).toUpperCase() + category.slice(1).toLowerCase()
      : 'Object';

  return (
    <div className="relative w-full h-full min-h-[360px] rounded-[var(--radius)] overflow-hidden border border-[var(--border)] bg-[var(--bg-viewport)] flex flex-col select-none">
      {/* Top Viewport Header (matching Studio, single-line non-wrapping) */}
      <div className="h-7 px-2 bg-[var(--bg-panel)] border-b border-[var(--border)] flex items-center justify-between gap-2 text-[11px] text-[var(--text)] flex-shrink-0 z-10">
        <div className="flex items-center gap-1.5 min-w-0 flex-1 overflow-hidden">
          <Box className="w-3.5 h-3.5 text-[var(--accent)] flex-shrink-0" aria-hidden="true" />
          <span className="truncate whitespace-nowrap font-medium text-[var(--text)]">
            {prettyCategory}
            {stageLabel ? ` · ${stageLabel}` : ''}
            {` · ${vertexCount.toLocaleString()}v / ${faceCount.toLocaleString()}f`}
          </span>
        </div>

        <div className="flex items-center gap-1.5 flex-shrink-0">
          <SegmentedControl
            ariaLabel="Shading mode"
            value={renderMode}
            onChange={setRenderMode}
            options={[
              { id: 'clay', label: 'Clay' },
              { id: 'shaded', label: 'Shaded' },
              { id: 'flat', label: 'Flat' },
              { id: 'normal', label: 'Normals' },
            ]}
          />

          <div className="w-px h-3.5 bg-[var(--border)]" aria-hidden="true" />

          <div className="flex items-center gap-0.5">
            <IconButton
              icon={Eye}
              size="xs"
              active={wireframe}
              title="Toggle Wireframe (W)"
              onClick={() => setWireframe(!wireframe)}
            >
              <span>Wire</span>
            </IconButton>
            <IconButton
              icon={RotateCw}
              size="xs"
              active={autoRotate}
              title="Toggle Auto-Rotate"
              onClick={() => setAutoRotate(!autoRotate)}
            />
            <IconButton
              icon={Grid}
              size="xs"
              active={showGrid}
              title="Toggle Grid Helper"
              onClick={() => setShowGrid(!showGrid)}
            />
            <IconButton
              icon={Maximize2}
              size="xs"
              title="Reset Camera (R)"
              onClick={resetCamera}
            />
          </div>
        </div>
      </div>

      {/* 3D Canvas Container */}
      <div className="relative flex-1 min-h-0 w-full">
        <div ref={containerRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

        {/* Loading Overlay */}
        {loadingMesh && (
          <div className="absolute inset-0 bg-[#1a1a1a]/60 flex flex-col items-center justify-center gap-2 z-20">
            <RefreshCw className="w-6 h-6 text-[var(--accent)] animate-spin" />
            <p className="text-[11px] font-medium text-[var(--text)]">Rendering 3D mesh...</p>
          </div>
        )}
      </div>
    </div>
  );
}
