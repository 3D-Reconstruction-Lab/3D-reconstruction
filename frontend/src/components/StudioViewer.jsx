import React, { useEffect, useRef, useState, useCallback, useImperativeHandle, forwardRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import { OBJExporter } from 'three/examples/jsm/exporters/OBJExporter.js';
import {
  Move,
  RotateCw,
  Maximize2,
  Trash2,
  Eraser,
  Camera,
  Eye,
  RefreshCw,
  Sun,
  Layers,
  Undo2,
  Redo2,
  Grid,
  ArrowDownToLine,
  Copy,
  FileDown,
  Axis3d,
  Grid3x3,
} from 'lucide-react';
import AxisGizmo from './AxisGizmo';
import SegmentedControl from './ui/SegmentedControl';
import IconButton from './ui/IconButton';
import {
  loadModelObject,
  applyMeshMaterial,
  disposeObject3D,
  computeGroundedTransform,
  snapObjectToFloor,
} from '../lib/meshUtils';
import {
  buildMeshEditCache,
  computeGroupWeights,
  applyWeightVertexColors,
} from '../lib/softEditUtils';

const STUDIO_CLAY_COLOR = 0xa8a29e;

const SCENE_TEMPLATES = {
  studio: {
    id: 'studio',
    label: 'Studio',
    background: 0x3d3d3d,
    floor: 0x363636,
    lightColor: 0xffffff,
    lightIntensity: 1.65,
    fillIntensity: 0.3,
  },
  living: {
    id: 'living',
    label: 'Living room',
    background: 0xe7dfd5,
    floor: 0xc2a88b,
    lightColor: 0xffedd5,
    lightIntensity: 1.65,
    fillIntensity: 0.28,
  },
  office: {
    id: 'office',
    label: 'Office',
    background: 0xdbe4ee,
    floor: 0x94a3b8,
    lightColor: 0xf8fafc,
    lightIntensity: 1.75,
    fillIntensity: 0.35,
  },
  showroom: {
    id: 'showroom',
    label: 'Showroom',
    background: 0x0f172a,
    floor: 0x1e293b,
    lightColor: 0xf8fafc,
    lightIntensity: 2.3,
    fillIntensity: 0.18,
  },
  outdoor: {
    id: 'outdoor',
    label: 'Outdoor',
    background: 0xbae6fd,
    floor: 0x65a30d,
    lightColor: 0xfffbeb,
    lightIntensity: 1.85,
    fillIntensity: 0.3,
  },
};

const SLOT_OFFSETS = [
  [0, 0],
  [1.6, 0],
  [-1.6, 0],
  [0, 1.6],
  [1.6, 1.6],
  [-1.6, 1.6],
  [0, -1.6],
  [1.6, -1.6],
  [-1.6, -1.6],
];

function getSlotOffset(index) {
  if (index < SLOT_OFFSETS.length) {
    return SLOT_OFFSETS[index];
  }
  const ring = Math.floor((index - SLOT_OFFSETS.length) / 8) + 2;
  const angle = ((index - SLOT_OFFSETS.length) % 8) * (Math.PI / 4);
  return [Math.cos(angle) * ring * 1.6, Math.sin(angle) * ring * 1.6];
}

function createContactShadowTexture() {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createRadialGradient(
    size / 2,
    size / 2,
    size * 0.05,
    size / 2,
    size / 2,
    size * 0.5
  );
  grad.addColorStop(0, 'rgba(15, 23, 42, 0.42)');
  grad.addColorStop(0.5, 'rgba(15, 23, 42, 0.18)');
  grad.addColorStop(1, 'rgba(15, 23, 42, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const texture = new THREE.CanvasTexture(canvas);
  texture.needsUpdate = true;
  return texture;
}

const StudioViewer = forwardRef(function StudioViewer(
  {
    items = [],
    selectedId = null,
    onSelect,
    template = 'studio',
    onTemplateChange,
    onRemoveItem,
    onDuplicateItem,
    onClearAll,
    onUpdateItemTransform,
    canUndo = false,
    canRedo = false,
    onUndo,
    onRedo,
    // Blender-style controlled props
    toolMode = 'translate', // 'select' | 'translate' | 'rotate' | 'scale' | 'soft'
    studioMode = 'object', // 'object' | 'edit'
    shadingMode = 'clay', // 'wireframe' | 'clay' | 'shaded'
    onShadingModeChange,
    wireframeOverlay = false,
    onWireframeOverlayChange,
    showGrid = true,
    onShowGridChange,
    showAxes = true,
    onShowAxesChange,
    groundSnap: groundSnapProp,
    onGroundSnapChange,
    gridSnap: gridSnapProp,
    onGridSnapChange,
    turntable: turntableProp,
    onTurntableChange,
    blenderHeader = true,
    onViewportFocus,
    onUpdateItemStats,
    onMeshError,
    // Phase 5: Soft-selection Edit Mode props
    softFalloff = 'smooth',
    softRadius = 0.35,
    onSoftRadiusChange,
    softConnectedOnly = false,
    onUpdateMeshEdits,
  },
  ref
) {
  const containerRef = useRef(null);
  const axisGizmoRef = useRef(null);

  const [internalShadingMode, setInternalShadingMode] = useState('clay');
  const [internalWireframeOverlay, setInternalWireframeOverlay] = useState(false);
  const [internalGroundSnap, setInternalGroundSnap] = useState(true);
  const [internalGridSnap, setInternalGridSnap] = useState(false);
  const [internalTurntable, setInternalTurntable] = useState(false);
  const [loadingCount, setLoadingCount] = useState(0);
  const [exportingGlb, setExportingGlb] = useState(false);

  const activeShadingMode = shadingMode ?? internalShadingMode;
  const setActiveShadingMode = onShadingModeChange ?? setInternalShadingMode;
  const activeWireframeOverlay = wireframeOverlay ?? internalWireframeOverlay;
  const setActiveWireframeOverlay = onWireframeOverlayChange ?? setInternalWireframeOverlay;
  const groundSnap = groundSnapProp ?? internalGroundSnap;
  const setGroundSnap = onGroundSnapChange ?? setInternalGroundSnap;
  const gridSnap = gridSnapProp ?? internalGridSnap;
  const setGridSnap = onGridSnapChange ?? setInternalGridSnap;

  const renderMode = activeShadingMode === 'shaded' ? 'shaded' : 'clay';
  const wireframe = activeShadingMode === 'wireframe';

  const [prefersReducedMotion, setPrefersReducedMotion] = useState(() => {
    if (typeof window !== 'undefined' && window.matchMedia) {
      return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    }
    return false;
  });
  const turntable = turntableProp ?? internalTurntable;
  const setTurntable = onTurntableChange ?? setInternalTurntable;

  // Three.js refs
  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const rendererRef = useRef(null);
  const controlsRef = useRef(null);
  const transformControlsRef = useRef(null);
  const transformHelperRef = useRef(null);
  const floorMatRef = useRef(null);
  const gridHelperRef = useRef(null);
  const axesHelperRef = useRef(null);
  const selectionBoxHelperRef = useRef(null);
  const softSphereRef = useRef(null);
  const softDragRef = useRef(null);
  const softHoverRef = useRef(null);
  const keyLightRef = useRef(null);
  const fillLightRef = useRef(null);
  const contactShadowRef = useRef({ geo: null, mat: null, tex: null });
  const loadedGroupsRef = useRef(new Map()); // id -> THREE.Group
  const loadingIdsRef = useRef(new Set());
  const isMountedRef = useRef(true);
  const isDraggingGizmoRef = useRef(false);

  // Latest state refs for event listeners
  const itemsRef = useRef(items);
  const selectedIdRef = useRef(selectedId);
  const renderModeRef = useRef(renderMode);
  const wireframeRef = useRef(wireframe);
  const wireframeOverlayRef = useRef(activeWireframeOverlay);
  const groundSnapRef = useRef(groundSnap);
  const onSelectRef = useRef(onSelect);
  const onUpdateTransformRef = useRef(onUpdateItemTransform);
  const onUpdateItemStatsRef = useRef(onUpdateItemStats);
  const onMeshErrorRef = useRef(onMeshError);
  const onSoftRadiusChangeRef = useRef(onSoftRadiusChange);
  const onUpdateMeshEditsRef = useRef(onUpdateMeshEdits);
  const softFalloffRef = useRef(softFalloff);
  const softRadiusRef = useRef(softRadius);
  const softConnectedOnlyRef = useRef(softConnectedOnly);
  const studioModeRef = useRef(studioMode);
  const toolModeRef = useRef(toolMode);

  useEffect(() => {
    itemsRef.current = items;
  }, [items]);

  useEffect(() => {
    selectedIdRef.current = selectedId;
  }, [selectedId]);

  useEffect(() => {
    renderModeRef.current = renderMode;
    wireframeRef.current = wireframe;
    wireframeOverlayRef.current = activeWireframeOverlay;
  }, [renderMode, wireframe, activeWireframeOverlay]);

  useEffect(() => {
    groundSnapRef.current = groundSnap;
  }, [groundSnap]);

  useEffect(() => {
    studioModeRef.current = studioMode;
    toolModeRef.current = toolMode;
  }, [studioMode, toolMode]);

  useEffect(() => {
    onSelectRef.current = onSelect;
  }, [onSelect]);

  useEffect(() => {
    onUpdateTransformRef.current = onUpdateItemTransform;
  }, [onUpdateItemTransform]);

  useEffect(() => {
    onUpdateItemStatsRef.current = onUpdateItemStats;
    onMeshErrorRef.current = onMeshError;
  }, [onUpdateItemStats, onMeshError]);

  useEffect(() => {
    onSoftRadiusChangeRef.current = onSoftRadiusChange;
    onUpdateMeshEditsRef.current = onUpdateMeshEdits;
    softFalloffRef.current = softFalloff;
    softRadiusRef.current = softRadius;
    softConnectedOnlyRef.current = softConnectedOnly;
  }, [onSoftRadiusChange, onUpdateMeshEdits, softFalloff, softRadius, softConnectedOnly]);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  // Listen for OS reduced-motion preference changes
  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const handleChange = (e) => {
      setPrefersReducedMotion(e.matches);
      if (e.matches) setTurntable(false);
    };
    mq.addEventListener('change', handleChange);
    return () => mq.removeEventListener('change', handleChange);
  }, []);

  // Initialize Three.js Studio Scene
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = container.clientWidth || 640;
    const height = container.clientHeight || 480;

    const scene = new THREE.Scene();
    const initialPreset = SCENE_TEMPLATES[template] || SCENE_TEMPLATES.studio;
    scene.background = new THREE.Color(initialPreset.background);
    scene.fog = new THREE.Fog(initialPreset.background, 9, 24);
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
    camera.position.set(3.2, 2.2, 4.0);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.85;
    rendererRef.current = renderer;

    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    // Procedural Image-Based Lighting (offline RoomEnvironment + PMREMGenerator)
    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    pmremGenerator.compileEquirectangularShader();
    const roomEnvironment = new RoomEnvironment();
    const envRT = pmremGenerator.fromScene(roomEnvironment, 0.04);
    scene.environment = envRT.texture;
    scene.environmentIntensity = 0.55;
    roomEnvironment.dispose();
    pmremGenerator.dispose();

    // OrbitControls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.autoRotate = false;
    controls.autoRotateSpeed = 1.5;
    controls.target.set(0, 0.45, 0);
    controls.maxPolarAngle = Math.PI / 2 - 0.03;
    controls.minDistance = 1.2;
    controls.maxDistance = 14;
    controlsRef.current = controls;

    // TransformControls
    const transformControls = new TransformControls(camera, renderer.domElement);
    const transformHelper = transformControls.getHelper();
    transformHelper.visible = false;
    scene.add(transformHelper);
    transformControlsRef.current = transformControls;
    transformHelperRef.current = transformHelper;

    const handleDraggingChanged = (event) => {
      isDraggingGizmoRef.current = event.value;
      controls.enabled = !event.value;
      if (!event.value && transformControls.object) {
        const obj = transformControls.object;
        if (groundSnapRef.current) {
          snapObjectToFloor(obj, 0);
        }
        const id = obj.userData.studioId;
        if (id && onUpdateTransformRef.current) {
          onUpdateTransformRef.current(
            id,
            {
              position: obj.position.toArray(),
              rotation: [obj.rotation.x, obj.rotation.y, obj.rotation.z],
              scale: obj.scale.toArray(),
            },
            true
          );
        }
      }
    };

    const handleObjectChange = () => {
      if (transformControls.object && groundSnapRef.current) {
        snapObjectToFloor(transformControls.object, 0);
      }
    };

    transformControls.addEventListener('dragging-changed', handleDraggingChanged);
    transformControls.addEventListener('objectChange', handleObjectChange);

    // Lighting
    const keyLight = new THREE.DirectionalLight(
      initialPreset.lightColor,
      initialPreset.lightIntensity
    );
    keyLight.position.set(4, 7, 5);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 25;
    keyLight.shadow.camera.left = -4.5;
    keyLight.shadow.camera.right = 4.5;
    keyLight.shadow.camera.top = 4.5;
    keyLight.shadow.camera.bottom = -4.5;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.02;
    scene.add(keyLight);
    keyLightRef.current = keyLight;

    const fillLight = new THREE.DirectionalLight(0x94a3b8, initialPreset.fillIntensity);
    fillLight.position.set(-4, 3, -3);
    scene.add(fillLight);
    fillLightRef.current = fillLight;

    // Large floor receiving soft shadows, fading into background fog
    const floorGeo = new THREE.PlaneGeometry(80, 80);
    const floorMat = new THREE.MeshStandardMaterial({
      color: initialPreset.floor,
      roughness: 0.92,
      metalness: 0.02,
    });
    const floorMesh = new THREE.Mesh(floorGeo, floorMat);
    floorMesh.rotation.x = -Math.PI / 2;
    floorMesh.position.y = 0;
    floorMesh.receiveShadow = true;
    floorMesh.userData.isFloor = true;
    scene.add(floorMesh);
    floorMatRef.current = floorMat;

    // Grid helper
    const gridHelper = new THREE.GridHelper(16, 32, 0x1a1a1a, 0x2a2a2a);
    gridHelper.position.y = 0.001;
    gridHelper.visible = showGrid;
    scene.add(gridHelper);
    gridHelperRef.current = gridHelper;

    // Axes helper
    const axesHelper = new THREE.AxesHelper(2);
    axesHelper.position.y = 0.002;
    axesHelper.visible = showAxes;
    scene.add(axesHelper);
    axesHelperRef.current = axesHelper;

    // Active object orange selection outline helper
    const selectionBoxHelper = new THREE.BoxHelper(new THREE.Object3D(), 0xffaa44);
    selectionBoxHelper.visible = false;
    scene.add(selectionBoxHelper);
    selectionBoxHelperRef.current = selectionBoxHelper;

    // Soft-selection radius sphere indicator (Edit Mode)
    const softSphereGroup = new THREE.Group();
    const softSphereGeo = new THREE.SphereGeometry(1, 24, 16);
    const softSphereMat = new THREE.MeshBasicMaterial({
      color: 0xe87d0d,
      transparent: true,
      opacity: 0.14,
      depthWrite: false,
    });
    const softSphereMesh = new THREE.Mesh(softSphereGeo, softSphereMat);
    const softSphereWireMat = new THREE.MeshBasicMaterial({
      color: 0xffaa44,
      wireframe: true,
      transparent: true,
      opacity: 0.25,
      depthWrite: false,
    });
    const softSphereWire = new THREE.Mesh(softSphereGeo, softSphereWireMat);
    softSphereGroup.add(softSphereMesh);
    softSphereGroup.add(softSphereWire);
    softSphereGroup.visible = false;
    scene.add(softSphereGroup);
    softSphereRef.current = softSphereGroup;

    // Shared procedural contact shadow disc for grounding objects
    const shadowTex = createContactShadowTexture();
    const shadowGeo = new THREE.PlaneGeometry(1.5, 1.5);
    const shadowMat = new THREE.MeshBasicMaterial({
      map: shadowTex,
      transparent: true,
      depthWrite: false,
    });
    contactShadowRef.current = { geo: shadowGeo, mat: shadowMat, tex: shadowTex };

    // Pointer click-to-select + Edit Mode soft-selection
    let pointerDownPos = { x: 0, y: 0 };
    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2();
    const tmpDir = new THREE.Vector3();
    const tmpWorldPt = new THREE.Vector3();
    const tmpLocalPt = new THREE.Vector3();
    const tmpScale = new THREE.Vector3();
    const tmpInvMat = new THREE.Matrix4();
    const tmpPlaneHit = new THREE.Vector3();

    const setPointerNdc = (e) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNdc, camera);
    };

    const getEditMeshes = () => {
      const selId = selectedIdRef.current;
      if (!selId || !loadedGroupsRef.current.has(selId)) return [];
      const group = loadedGroupsRef.current.get(selId);
      if (!group.visible) return [];
      const meshes = [];
      group.traverse((c) => {
        if (c.isMesh && !c.userData?.isContactShadow && !c.userData?.isWireframeOverlay) {
          meshes.push(c);
        }
      });
      return meshes;
    };

    const findNearestVertexInHit = (hit) => {
      const mesh = hit.object;
      const posAttr = mesh.geometry.attributes.position;
      if (!posAttr) return null;
      mesh.updateMatrixWorld(true);
      const face = hit.face;
      const candidates = face ? [face.a, face.b, face.c] : [0];
      let bestIdx = candidates[0];
      let bestDistSq = Infinity;
      for (const vi of candidates) {
        tmpLocalPt.fromBufferAttribute(posAttr, vi);
        tmpWorldPt.copy(tmpLocalPt).applyMatrix4(mesh.matrixWorld);
        const d2 = tmpWorldPt.distanceToSquared(hit.point);
        if (d2 < bestDistSq) {
          bestDistSq = d2;
          bestIdx = vi;
        }
      }
      const pickedLocalPos = new THREE.Vector3().fromBufferAttribute(posAttr, bestIdx);
      const pickedWorldPos = pickedLocalPos.clone().applyMatrix4(mesh.matrixWorld);
      return { mesh, vertexIndex: bestIdx, pickedLocalPos, pickedWorldPos };
    };

    const getLocalRadius = (mesh, worldRadius) => {
      mesh.getWorldScale(tmpScale);
      const avgScale =
        (Math.abs(tmpScale.x) + Math.abs(tmpScale.y) + Math.abs(tmpScale.z)) / 3 || 1;
      return worldRadius / avgScale;
    };

    const updateHoverWeights = (hoverInfo) => {
      if (!hoverInfo) {
        if (softSphereRef.current) softSphereRef.current.visible = false;
        return;
      }
      const { mesh, vertexIndex, pickedLocalPos, pickedWorldPos } = hoverInfo;
      const radius = softRadiusRef.current;
      if (softSphereRef.current) {
        softSphereRef.current.position.copy(pickedWorldPos);
        softSphereRef.current.scale.setScalar(radius);
        softSphereRef.current.visible = true;
      }
      const cache = (mesh.userData.editCache ||= buildMeshEditCache(mesh.geometry));
      const localRadius = getLocalRadius(mesh, radius);
      const weights = computeGroupWeights(
        cache,
        mesh.geometry.attributes.position.array,
        vertexIndex,
        pickedLocalPos,
        localRadius,
        softFalloffRef.current,
        softConnectedOnlyRef.current
      );
      applyWeightVertexColors(mesh.geometry, cache, weights);
    };

    const handlePointerDown = (e) => {
      onViewportFocus?.();
      pointerDownPos = { x: e.clientX, y: e.clientY };

      if (studioModeRef.current === 'edit' && e.button === 0) {
        setPointerNdc(e);
        const editMeshes = getEditMeshes();
        const hits = raycaster.intersectObjects(editMeshes, false);
        if (hits.length > 0) {
          const picked = findNearestVertexInHit(hits[0]);
          if (picked) {
            const { mesh, vertexIndex, pickedLocalPos, pickedWorldPos } = picked;
            const posAttr = mesh.geometry.attributes.position;
            const cache = (mesh.userData.editCache ||= buildMeshEditCache(mesh.geometry));
            const startPositions = new Float32Array(posAttr.array);
            const localRadius = getLocalRadius(mesh, softRadiusRef.current);
            const weights = computeGroupWeights(
              cache,
              startPositions,
              vertexIndex,
              pickedLocalPos,
              localRadius,
              softFalloffRef.current,
              softConnectedOnlyRef.current
            );
            applyWeightVertexColors(mesh.geometry, cache, weights);

            camera.getWorldDirection(tmpDir).negate();
            const dragPlane = new THREE.Plane().setFromNormalAndCoplanarPoint(
              tmpDir,
              pickedWorldPos
            );

            controls.enabled = false;
            softDragRef.current = {
              itemId: selectedIdRef.current,
              mesh,
              cache,
              startPositions,
              weights,
              startWorldPos: pickedWorldPos.clone(),
              startLocalPos: pickedLocalPos.clone(),
              dragPlane,
            };
          }
        }
      }
    };

    const handlePointerMove = (e) => {
      if (studioModeRef.current !== 'edit') {
        if (softSphereRef.current?.visible) softSphereRef.current.visible = false;
        return;
      }

      const drag = softDragRef.current;
      if (drag) {
        setPointerNdc(e);
        if (raycaster.ray.intersectPlane(drag.dragPlane, tmpPlaneHit)) {
          const { mesh, cache, startPositions, weights, startWorldPos, startLocalPos } = drag;
          mesh.updateMatrixWorld(true);
          tmpInvMat.copy(mesh.matrixWorld).invert();
          const endLocal = tmpPlaneHit.clone().applyMatrix4(tmpInvMat);
          const localDeltaX = endLocal.x - startLocalPos.x;
          const localDeltaY = endLocal.y - startLocalPos.y;
          const localDeltaZ = endLocal.z - startLocalPos.z;

          const posAttr = mesh.geometry.attributes.position;
          const arr = posAttr.array;
          for (let gid = 0; gid < cache.groupCount; gid++) {
            const w = weights[gid];
            if (w <= 0) continue;
            const verts = cache.groupVertices[gid];
            const dx = localDeltaX * w;
            const dy = localDeltaY * w;
            const dz = localDeltaZ * w;
            for (let k = 0; k < verts.length; k++) {
              const vi = verts[k];
              arr[vi * 3] = startPositions[vi * 3] + dx;
              arr[vi * 3 + 1] = startPositions[vi * 3 + 1] + dy;
              arr[vi * 3 + 2] = startPositions[vi * 3 + 2] + dz;
            }
          }
          posAttr.needsUpdate = true;
          mesh.geometry.computeVertexNormals();
          mesh.geometry.computeBoundingBox();
          mesh.geometry.computeBoundingSphere();

          if (softSphereRef.current) {
            softSphereRef.current.position.copy(tmpPlaneHit);
            softSphereRef.current.scale.setScalar(softRadiusRef.current);
            softSphereRef.current.visible = true;
          }
        }
        return;
      }

      // Hover preview in Edit Mode
      setPointerNdc(e);
      const editMeshes = getEditMeshes();
      if (editMeshes.length === 0) {
        softHoverRef.current = null;
        if (softSphereRef.current) softSphereRef.current.visible = false;
        return;
      }
      const hits = raycaster.intersectObjects(editMeshes, false);
      if (hits.length > 0) {
        const picked = findNearestVertexInHit(hits[0]);
        softHoverRef.current = picked;
        updateHoverWeights(picked);
      } else {
        softHoverRef.current = null;
        if (softSphereRef.current) softSphereRef.current.visible = false;
      }
    };

    const handlePointerUp = (e) => {
      if (softDragRef.current) {
        const { itemId, mesh } = softDragRef.current;
        softDragRef.current = null;
        controls.enabled = true;

        const group = loadedGroupsRef.current.get(itemId);
        if (group && groundSnapRef.current) {
          snapObjectToFloor(group, 0);
        }

        const posAttr = mesh.geometry.attributes.position;
        const snapshot = new Float32Array(posAttr.array);
        mesh.userData.appliedEditRef = snapshot;
        if (itemId && mesh.userData.meshKey && onUpdateMeshEditsRef.current) {
          onUpdateMeshEditsRef.current(itemId, mesh.userData.meshKey, snapshot, true);
        }
        return;
      }

      if (studioModeRef.current === 'edit') return;
      if (isDraggingGizmoRef.current) return;
      const dx = e.clientX - pointerDownPos.x;
      const dy = e.clientY - pointerDownPos.y;
      if (Math.hypot(dx, dy) > 5) return;

      setPointerNdc(e);
      const selectableRoots = Array.from(loadedGroupsRef.current.values()).filter(
        (g) => g.visible
      );
      const hits = raycaster.intersectObjects(selectableRoots, true);

      if (hits.length > 0) {
        let obj = hits[0].object;
        while (obj && !obj.userData?.studioId) {
          obj = obj.parent;
        }
        if (obj && obj.userData.studioId) {
          onSelectRef.current?.(obj.userData.studioId);
          return;
        }
      }
      onSelectRef.current?.(null);
    };

    const handleWheel = (e) => {
      if (studioModeRef.current !== 'edit') return;
      e.preventDefault();
      e.stopPropagation();
      const factor = e.deltaY < 0 ? 1.1 : 0.9;
      const next = Math.min(3.0, Math.max(0.05, Math.round(softRadiusRef.current * factor * 100) / 100));
      softRadiusRef.current = next;
      onSoftRadiusChangeRef.current?.(next);
      if (softHoverRef.current) {
        updateHoverWeights(softHoverRef.current);
      } else if (softSphereRef.current?.visible) {
        softSphereRef.current.scale.setScalar(next);
      }
    };

    renderer.domElement.addEventListener('pointerdown', handlePointerDown);
    renderer.domElement.addEventListener('pointermove', handlePointerMove);
    renderer.domElement.addEventListener('pointerup', handlePointerUp);
    renderer.domElement.addEventListener('wheel', handleWheel, { passive: false, capture: true });

    // ResizeObserver for responsive canvas
    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = entry.contentRect.width;
        const h = entry.contentRect.height;
        if (w > 0 && h > 0) {
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
          renderer.setSize(w, h);
        }
      }
    });
    resizeObserver.observe(container);

    // Animation loop
    let animId;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      controls.update();
      if (selectionBoxHelperRef.current?.visible) {
        selectionBoxHelperRef.current.update();
      }
      axisGizmoRef.current?.update(camera.quaternion);
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(animId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointerdown', handlePointerDown);
      renderer.domElement.removeEventListener('pointermove', handlePointerMove);
      renderer.domElement.removeEventListener('pointerup', handlePointerUp);
      renderer.domElement.removeEventListener('wheel', handleWheel, { capture: true });

      transformControls.removeEventListener('dragging-changed', handleDraggingChanged);
      transformControls.removeEventListener('objectChange', handleObjectChange);
      transformControls.detach();
      transformControls.dispose();
      controls.dispose();

      for (const group of loadedGroupsRef.current.values()) {
        scene.remove(group);
        disposeObject3D(group);
      }
      loadedGroupsRef.current.clear();

      floorGeo.dispose();
      floorMat.dispose();
      gridHelper.dispose();
      axesHelper.dispose();
      selectionBoxHelper.dispose();
      softSphereGeo.dispose();
      softSphereMat.dispose();
      softSphereWireMat.dispose();
      shadowGeo.dispose();
      shadowMat.dispose();
      shadowTex.dispose();
      scene.environment = null;
      envRT.dispose();

      renderer.dispose();
      if (container && renderer.domElement && renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  // Apply Scene Template changes in place
  useEffect(() => {
    const preset = SCENE_TEMPLATES[template] || SCENE_TEMPLATES.studio;
    if (sceneRef.current) {
      sceneRef.current.background = new THREE.Color(preset.background);
      if (sceneRef.current.fog) {
        sceneRef.current.fog.color.setHex(preset.background);
      }
    }
    if (floorMatRef.current) {
      floorMatRef.current.color.setHex(preset.floor);
    }
    if (keyLightRef.current) {
      keyLightRef.current.color.setHex(preset.lightColor);
      keyLightRef.current.intensity = preset.lightIntensity;
    }
    if (fillLightRef.current) {
      fillLightRef.current.intensity = preset.fillIntensity;
    }
  }, [template]);

  // Sync Turntable state (respecting prefers-reduced-motion)
  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = turntable && !prefersReducedMotion;
    }
  }, [turntable, prefersReducedMotion]);

  // Sync Grid & Axes visibility
  useEffect(() => {
    if (gridHelperRef.current) {
      gridHelperRef.current.visible = showGrid || gridSnap;
    }
    if (axesHelperRef.current) {
      axesHelperRef.current.visible = showAxes;
    }
  }, [showGrid, showAxes, gridSnap]);

  // Sync TransformControls mode & Grid Snapping
  useEffect(() => {
    const tc = transformControlsRef.current;
    if (!tc) return;
    const validMode =
      toolMode === 'translate' || toolMode === 'rotate' || toolMode === 'scale'
        ? toolMode
        : 'translate';
    tc.setMode(validMode);
    if (gridSnap) {
      tc.setTranslationSnap(0.25);
      tc.setRotationSnap(THREE.MathUtils.degToRad(15));
      tc.setScaleSnap(0.1);
    } else {
      tc.setTranslationSnap(null);
      tc.setRotationSnap(null);
      tc.setScaleSnap(null);
    }
  }, [toolMode, gridSnap]);

  // Sync TransformControls attachment to selectedId, visibility, toolMode, and studioMode
  useEffect(() => {
    const tc = transformControlsRef.current;
    const helper = transformHelperRef.current;
    if (!tc || !helper) return;

    const selectedItem = items.find((i) => i.id === selectedId);
    const isVisible = selectedItem ? selectedItem.visible !== false : false;
    const showGizmo =
      studioMode === 'object' &&
      (toolMode === 'translate' || toolMode === 'rotate' || toolMode === 'scale');

    if (selectedId && isVisible && loadedGroupsRef.current.has(selectedId)) {
      const targetGroup = loadedGroupsRef.current.get(selectedId);
      if (selectionBoxHelperRef.current) {
        selectionBoxHelperRef.current.setFromObject(targetGroup);
        selectionBoxHelperRef.current.visible = true;
      }
      if (showGizmo) {
        tc.attach(targetGroup);
        helper.visible = true;
      } else {
        tc.detach();
        helper.visible = false;
      }
    } else {
      if (selectionBoxHelperRef.current) {
        selectionBoxHelperRef.current.visible = false;
      }
      tc.detach();
      helper.visible = false;
    }
  }, [selectedId, items, toolMode, studioMode]);

  // Sync OrbitControls zoom & soft sphere visibility with studioMode
  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.enableZoom = studioMode !== 'edit';
    }
    if (studioMode !== 'edit' && softSphereRef.current) {
      softSphereRef.current.visible = false;
    }
  }, [studioMode]);

  // Sync Material mode, Wireframe, Wireframe Overlay & Edit Mode vertexColors
  useEffect(() => {
    const showOverlay = !wireframe && (activeWireframeOverlay || studioMode === 'edit');
    for (const [id, group] of loadedGroupsRef.current.entries()) {
      const isEditTarget = studioMode === 'edit' && id === selectedId;
      group.traverse((child) => {
        if (child.isMesh && !child.userData.isContactShadow && !child.userData.isWireframeOverlay) {
          const vertCount = child.geometry?.attributes?.position?.count || 0;
          const useVC = isEditTarget && vertCount <= 200000;
          if (useVC) {
            const cache = (child.userData.editCache ||= buildMeshEditCache(child.geometry));
            applyWeightVertexColors(child.geometry, cache, null);
          }
          applyMeshMaterial(child, renderMode, wireframe, STUDIO_CLAY_COLOR, useVC);
          let overlay = child.children.find((c) => c.userData?.isWireframeOverlay);
          if (showOverlay) {
            if (!overlay) {
              const overlayMat = new THREE.MeshBasicMaterial({
                color: 0x111111,
                wireframe: true,
                transparent: true,
                opacity: 0.25,
                depthTest: true,
                polygonOffset: true,
                polygonOffsetFactor: -1,
                polygonOffsetUnits: -1,
              });
              overlay = new THREE.Mesh(child.geometry, overlayMat);
              overlay.userData.isWireframeOverlay = true;
              overlay.raycast = () => {};
              child.add(overlay);
            }
            overlay.visible = true;
          } else if (overlay) {
            overlay.visible = false;
          }
        }
      });
    }
  }, [renderMode, wireframe, activeWireframeOverlay, studioMode, selectedId]);

  // Sync items list -> Three.js scene (add, remove, visibility, numerical transforms)
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;

    const itemIds = new Set(items.map((item) => item.id));

    // 1. Remove deleted objects and dispose their GPU resources
    for (const [id, group] of loadedGroupsRef.current.entries()) {
      if (!itemIds.has(id)) {
        if (transformControlsRef.current?.object === group) {
          transformControlsRef.current.detach();
          if (transformHelperRef.current) {
            transformHelperRef.current.visible = false;
          }
        }
        scene.remove(group);
        disposeObject3D(group);
        loadedGroupsRef.current.delete(id);
      }
    }

    if (selectedId && !itemIds.has(selectedId)) {
      onSelectRef.current?.(null);
    }

    // 2. Sync visibility & external transforms (numerical edits, undo/redo) on existing objects
    if (!isDraggingGizmoRef.current) {
      for (const item of items) {
        const group = loadedGroupsRef.current.get(item.id);
        if (!group) continue;
        group.visible = item.visible !== false;
        if (item.transform) {
          group.position.fromArray(item.transform.position);
          group.rotation.set(
            item.transform.rotation[0],
            item.transform.rotation[1],
            item.transform.rotation[2]
          );
          group.scale.fromArray(item.transform.scale);
          group.updateMatrixWorld(true);
        }

        // Sync vertex edits (undo/redo, reset mesh, load scene)
        if (!softDragRef.current) {
          let geometryChanged = false;
          group.traverse((child) => {
            if (child.isMesh && child.userData?.meshKey && child.userData?.originalPositions) {
              const targetEdit = item.meshEdits?.[child.userData.meshKey] || null;
              if (targetEdit !== child.userData.appliedEditRef) {
                const srcArr = targetEdit || child.userData.originalPositions;
                const posAttr = child.geometry.attributes.position;
                if (posAttr && srcArr.length === posAttr.array.length) {
                  posAttr.array.set(srcArr);
                  posAttr.needsUpdate = true;
                  child.geometry.computeVertexNormals();
                  child.geometry.computeBoundingBox();
                  child.geometry.computeBoundingSphere();
                  child.userData.appliedEditRef = targetEdit;
                  geometryChanged = true;
                }
              }
            }
          });
          if (geometryChanged && groundSnapRef.current) {
            snapObjectToFloor(group, 0);
          }
        }
      }
    }

    // 3. Load newly added objects
    const itemsToLoad = items.filter(
      (item) => !loadedGroupsRef.current.has(item.id) && !loadingIdsRef.current.has(item.id)
    );
    if (itemsToLoad.length === 0) return;

    itemsToLoad.forEach((item) => loadingIdsRef.current.add(item.id));
    setLoadingCount(loadingIdsRef.current.size);

    itemsToLoad.forEach(async (item) => {
      try {
        const loadedObj = await loadModelObject(item.glbUrl, item.objUrl);
        const stillExists = itemsRef.current.some((i) => i.id === item.id);
        if (!isMountedRef.current || !sceneRef.current || !stillExists) {
          disposeObject3D(loadedObj);
          return;
        }

        let totalVerts = 0;
        let totalFaces = 0;
        let meshIdx = 0;
        const showOverlay =
          !wireframeRef.current &&
          (wireframeOverlayRef.current || studioModeRef.current === 'edit');

        loadedObj.traverse((child) => {
          if (child.isMesh && child.geometry) {
            const meshKey = `mesh-${meshIdx++}`;
            child.userData.meshKey = meshKey;
            const posAttr = child.geometry.attributes.position;
            if (posAttr) {
              child.userData.originalPositions = new Float32Array(posAttr.array);
              const existingEdit = item.meshEdits?.[meshKey] || null;
              if (existingEdit && existingEdit.length === posAttr.array.length) {
                posAttr.array.set(existingEdit);
                posAttr.needsUpdate = true;
                child.geometry.computeVertexNormals();
                child.geometry.computeBoundingBox();
                child.geometry.computeBoundingSphere();
                child.userData.appliedEditRef = existingEdit;
              } else {
                child.userData.appliedEditRef = null;
              }
              totalVerts += posAttr.count;
            }
            if (!child.geometry.attributes.normal) {
              child.geometry.computeVertexNormals();
            }
            if (child.geometry.index) {
              totalFaces += Math.floor(child.geometry.index.count / 3);
            } else if (posAttr) {
              totalFaces += Math.floor(posAttr.count / 3);
            }
            child.castShadow = true;
            child.receiveShadow = true;
            applyMeshMaterial(
              child,
              renderModeRef.current,
              wireframeRef.current,
              STUDIO_CLAY_COLOR
            );
            if (showOverlay) {
              const overlayMat = new THREE.MeshBasicMaterial({
                color: 0x111111,
                wireframe: true,
                transparent: true,
                opacity: 0.25,
                depthTest: true,
                polygonOffset: true,
                polygonOffsetFactor: -1,
                polygonOffsetUnits: -1,
              });
              const overlay = new THREE.Mesh(child.geometry, overlayMat);
              overlay.userData.isWireframeOverlay = true;
              overlay.raycast = () => {};
              child.add(overlay);
            }
          }
        });

        const norm = computeGroundedTransform(loadedObj, item.targetSize || 1.2);
        loadedObj.scale.setScalar(norm.scale);
        loadedObj.position.copy(norm.position);

        const wrapper = new THREE.Group();
        wrapper.userData.studioId = item.id;
        wrapper.userData.label = item.label;
        wrapper.visible = item.visible !== false;
        wrapper.add(loadedObj);

        if (contactShadowRef.current.geo && contactShadowRef.current.mat) {
          const contactMesh = new THREE.Mesh(
            contactShadowRef.current.geo,
            contactShadowRef.current.mat
          );
          contactMesh.rotation.x = -Math.PI / 2;
          contactMesh.position.y = 0.002;
          contactMesh.userData.isContactShadow = true;
          wrapper.add(contactMesh);
        }

        if (item.transform) {
          wrapper.position.fromArray(item.transform.position);
          wrapper.rotation.set(
            item.transform.rotation[0],
            item.transform.rotation[1],
            item.transform.rotation[2]
          );
          wrapper.scale.fromArray(item.transform.scale);
          if (groundSnapRef.current) {
            snapObjectToFloor(wrapper, 0);
          }
        } else if (item.centerAtOrigin) {
          wrapper.position.set(0, 0, 0);
          snapObjectToFloor(wrapper, 0);
        } else {
          const slotIdx =
            typeof item.slotIndex === 'number'
              ? item.slotIndex
              : Math.max(0, itemsRef.current.findIndex((i) => i.id === item.id));
          const [ox, oz] = getSlotOffset(slotIdx);
          wrapper.position.set(ox, 0, oz);
          snapObjectToFloor(wrapper, 0);
        }

        sceneRef.current.add(wrapper);
        loadedGroupsRef.current.set(item.id, wrapper);
        onSelectRef.current?.(item.id);

        if (totalVerts > 0 && onUpdateItemStatsRef.current) {
          onUpdateItemStatsRef.current(item.id, {
            vertexCount: totalVerts,
            faceCount: totalFaces,
          });
        }

        if (!item.transform && onUpdateTransformRef.current) {
          onUpdateTransformRef.current(
            item.id,
            {
              position: wrapper.position.toArray(),
              rotation: [wrapper.rotation.x, wrapper.rotation.y, wrapper.rotation.z],
              scale: wrapper.scale.toArray(),
            },
            false
          );
        }
      } catch (err) {
        console.error(`Failed to load studio mesh ${item.label}:`, err);
        onMeshErrorRef.current?.(item.id, err);
      } finally {
        loadingIdsRef.current.delete(item.id);
        if (isMountedRef.current) {
          setLoadingCount(loadingIdsRef.current.size);
        }
      }
    });
  }, [items]);

  const handleSaveImage = useCallback(() => {
    const renderer = rendererRef.current;
    const scene = sceneRef.current;
    const camera = cameraRef.current;
    const helper = transformHelperRef.current;
    if (!renderer || !scene || !camera) return;

    const prevHelperVisible = helper ? helper.visible : false;
    if (helper) helper.visible = false;

    renderer.render(scene, camera);
    const dataUrl = renderer.domElement.toDataURL('image/png');

    if (helper) helper.visible = prevHelperVisible;

    const link = document.createElement('a');
    link.download = `pixel2mesh-studio-${Date.now()}.png`;
    link.href = dataUrl;
    link.click();
  }, []);

  const handleExportSceneGlb = useCallback(() => {
    if (loadedGroupsRef.current.size === 0) return;
    setExportingGlb(true);

    const exportGroup = new THREE.Group();
    exportGroup.name = 'Pixel2MeshStudioScene';

    for (const group of loadedGroupsRef.current.values()) {
      if (!group.visible) continue;
      const cloned = group.clone(true);
      // Remove contact shadow discs and wireframe overlays from exported GLB
      const toRemove = [];
      cloned.traverse((child) => {
        if (child.userData?.isContactShadow || child.userData?.isWireframeOverlay) {
          toRemove.push(child);
        }
      });
      toRemove.forEach((child) => child.parent?.remove(child));
      exportGroup.add(cloned);
    }

    const exporter = new GLTFExporter();
    exporter.parse(
      exportGroup,
      (result) => {
        const blob = new Blob([result], { type: 'model/gltf-binary' });
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = `pixel2mesh-studio-scene-${Date.now()}.glb`;
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        setExportingGlb(false);
      },
      (err) => {
        console.error('Failed to export Studio GLB:', err);
        setExportingGlb(false);
      },
      { binary: true }
    );
  }, []);

  const handleExportSceneObj = useCallback(() => {
    if (loadedGroupsRef.current.size === 0) return;
    const exportGroup = new THREE.Group();
    exportGroup.name = 'Pixel2MeshStudioScene';

    for (const group of loadedGroupsRef.current.values()) {
      if (!group.visible) continue;
      const cloned = group.clone(true);
      const toRemove = [];
      cloned.traverse((child) => {
        if (child.userData?.isContactShadow || child.userData?.isWireframeOverlay) {
          toRemove.push(child);
        }
      });
      toRemove.forEach((child) => child.parent?.remove(child));
      exportGroup.add(cloned);
    }

    const exporter = new OBJExporter();
    const objText = exporter.parse(exportGroup);
    const blob = new Blob([objText], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `pixel2mesh-studio-scene-${Date.now()}.obj`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, []);

  const snapCameraToAxis = useCallback((dir) => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;
    const dist = camera.position.distanceTo(controls.target) || 4.5;
    const offset = dir.clone().normalize().multiplyScalar(dist);
    camera.position.copy(controls.target).add(offset);
    if (Math.abs(dir.y) > 0.99) {
      camera.up.set(0, 0, dir.y > 0 ? -1 : 1);
    } else {
      camera.up.set(0, 1, 0);
    }
    camera.lookAt(controls.target);
    controls.update();
  }, []);

  const frameBox = useCallback((box) => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls || box.isEmpty()) return;
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z, 0.5);
    const fov = THREE.MathUtils.degToRad(camera.fov);
    const dist = (maxDim / (2 * Math.tan(fov / 2))) * 1.6;
    const dir = camera.position.clone().sub(controls.target).normalize();
    if (dir.lengthSq() < 1e-6) dir.set(0.6, 0.4, 0.7).normalize();
    controls.target.copy(center);
    camera.position.copy(center).addScaledVector(dir, Math.max(dist, 1.5));
    controls.update();
  }, []);

  const frameSelected = useCallback(() => {
    const id = selectedIdRef.current;
    if (!id || !loadedGroupsRef.current.has(id)) return;
    const group = loadedGroupsRef.current.get(id);
    group.updateMatrixWorld(true);
    const box = new THREE.Box3();
    group.traverse((c) => {
      if (c.isMesh && !c.userData?.isContactShadow && !c.userData?.isWireframeOverlay) {
        box.expandByObject(c);
      }
    });
    frameBox(box);
  }, [frameBox]);

  const frameAll = useCallback(() => {
    const box = new THREE.Box3();
    for (const group of loadedGroupsRef.current.values()) {
      if (!group.visible) continue;
      group.updateMatrixWorld(true);
      group.traverse((c) => {
        if (c.isMesh && !c.userData?.isContactShadow && !c.userData?.isWireframeOverlay) {
          box.expandByObject(c);
        }
      });
    }
    if (box.isEmpty()) {
      const camera = cameraRef.current;
      const controls = controlsRef.current;
      if (camera && controls) {
        controls.target.set(0, 0.45, 0);
        camera.position.set(3.2, 2.2, 4.0);
        controls.update();
      }
      return;
    }
    frameBox(box);
  }, [frameBox]);

  useImperativeHandle(
    ref,
    () => ({
      saveImage: handleSaveImage,
      exportGlb: handleExportSceneGlb,
      exportObj: handleExportSceneObj,
      frameSelected,
      frameAll,
      isExportingGlb: () => exportingGlb,
    }),
    [handleSaveImage, handleExportSceneGlb, handleExportSceneObj, frameSelected, frameAll, exportingGlb]
  );

  const selectedItem = items.find((item) => item.id === selectedId);
  const focusRing =
    'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500';

  return (
    <div
      className="relative w-full h-full overflow-hidden bg-[var(--bg-viewport)] flex flex-col select-none"
      onPointerDown={() => onViewportFocus?.()}
    >
      {/* Viewport Header (inside viewport, top) */}
      {blenderHeader && (
        <div className="h-7 px-2 bg-[var(--bg-panel)] border-b border-[var(--border)] flex items-center justify-between gap-2 text-[11px] text-[var(--text)] z-10 flex-shrink-0">
          {/* Left: Lighting Presets */}
          <div className="flex items-center gap-1" role="group" aria-label="Lighting presets">
            <Sun className="w-3 h-3 text-[var(--accent)] mr-0.5 flex-shrink-0" aria-hidden="true" />
            {Object.values(SCENE_TEMPLATES).map((preset) => {
              const active = template === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => onTemplateChange?.(preset.id)}
                  aria-pressed={active}
                  className={`px-1.5 h-[20px] rounded-[var(--radius)] text-[11px] transition-colors ${
                    active
                      ? 'bg-[var(--accent)] text-white font-medium'
                      : 'text-[var(--text)] hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  {preset.label}
                </button>
              );
            })}
          </div>

          {/* Right: Shading Mode & Overlays */}
          <div className="flex items-center gap-1.5">
            <SegmentedControl
              ariaLabel="Shading mode"
              value={activeShadingMode}
              onChange={setActiveShadingMode}
              options={[
                { id: 'wireframe', label: 'Wireframe' },
                { id: 'clay', label: 'Clay' },
                { id: 'shaded', label: 'Shaded' },
              ]}
            />

            <div className="w-px h-3.5 bg-[var(--border)]" aria-hidden="true" />

            {/* Overlay Toggles: Grid, Axes, Wireframe Overlay */}
            <div className="flex items-center gap-0.5">
              <IconButton
                icon={Grid3x3}
                size="xs"
                active={showGrid}
                title="Toggle Floor Grid"
                onClick={() => onShowGridChange?.(!showGrid)}
              >
                <span>Grid</span>
              </IconButton>
              <IconButton
                icon={Axis3d}
                size="xs"
                active={showAxes}
                title="Toggle World Axes"
                onClick={() => onShowAxesChange?.(!showAxes)}
              >
                <span>Axes</span>
              </IconButton>
              <IconButton
                icon={Eye}
                size="xs"
                active={activeWireframeOverlay}
                title="Toggle Wireframe Overlay"
                onClick={() => setActiveWireframeOverlay(!activeWireframeOverlay)}
              >
                <span>Wire</span>
              </IconButton>
            </div>

            <div className="w-px h-3.5 bg-[var(--border)]" aria-hidden="true" />

            {/* Snapping & Turntable */}
            <div className="flex items-center gap-0.5">
              <IconButton
                icon={ArrowDownToLine}
                size="xs"
                active={groundSnap}
                title="Snap to Ground (Y = 0)"
                onClick={() => setGroundSnap(!groundSnap)}
              />
              <IconButton
                icon={Grid}
                size="xs"
                active={gridSnap}
                title="Grid Snapping (0.25m / 15°)"
                onClick={() => setGridSnap(!gridSnap)}
              />
              <IconButton
                icon={RotateCw}
                size="xs"
                active={turntable && !prefersReducedMotion}
                disabled={prefersReducedMotion}
                title="Turntable Auto-Rotate"
                onClick={() => setTurntable(!turntable)}
              />
            </div>
          </div>
        </div>
      )}

      {/* 3D Canvas Container */}
      <div className="relative flex-1 min-h-0 w-full">
        <div ref={containerRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

        {/* Top-Right Axis Gizmo */}
        <div className="absolute top-2.5 right-2.5 z-10 pointer-events-none">
          <AxisGizmo ref={axisGizmoRef} onSnapAxis={snapCameraToAxis} />
        </div>

        {/* Loading Overlay */}
        {loadingCount > 0 && (
          <div className="absolute inset-0 bg-[#1a1a1a]/60 flex flex-col items-center justify-center gap-2 z-20 pointer-events-none">
            <RefreshCw className="w-6 h-6 text-[var(--accent)] animate-spin" />
            <p className="text-[11px] font-medium text-[var(--text)]">Loading mesh...</p>
          </div>
        )}

        {/* Empty State Hint */}
        {items.length === 0 && loadingCount === 0 && (
          <div className="absolute inset-0 flex items-center justify-center pointer-events-none z-10">
            <div className="px-4 py-2.5 rounded-[var(--radius)] bg-[var(--bg-panel)] border border-[var(--border)] text-center max-w-xs">
              <p className="text-xs font-medium text-[var(--text)]">Viewport Empty</p>
              <p className="text-[11px] text-[var(--text-muted)] mt-1">
                Use <span className="text-[var(--accent)]">Add &gt; From Demo Gallery</span> or{' '}
                <span className="text-[var(--accent)]">From Photo</span>, or drop a .glb / .obj file.
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
});

export default StudioViewer;
