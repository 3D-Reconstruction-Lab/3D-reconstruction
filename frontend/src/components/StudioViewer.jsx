import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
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
} from 'lucide-react';
import {
  loadModelObject,
  applyMeshMaterial,
  disposeObject3D,
  computeGroundedTransform,
  snapObjectToFloor,
} from '../lib/meshUtils';

const STUDIO_CLAY_COLOR = 0xa8a29e;

const SCENE_TEMPLATES = {
  studio: {
    id: 'studio',
    label: 'Studio',
    background: 0xe2e8f0,
    floor: 0xd1d5db,
    lightColor: 0xffffff,
    lightIntensity: 1.65,
    fillIntensity: 0.25,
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

export default function StudioViewer({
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
}) {
  const containerRef = useRef(null);

  const [renderMode, setRenderMode] = useState('clay'); // 'clay' | 'shaded'
  const [wireframe, setWireframe] = useState(false);
  const [transformMode, setTransformMode] = useState('translate'); // 'translate' | 'rotate' | 'scale'
  const [groundSnap, setGroundSnap] = useState(true);
  const [gridSnap, setGridSnap] = useState(false);
  const [loadingCount, setLoadingCount] = useState(0);
  const [exportingGlb, setExportingGlb] = useState(false);

  const [prefersReducedMotion, setPrefersReducedMotion] = useState(() => {
    if (typeof window !== 'undefined' && window.matchMedia) {
      return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    }
    return false;
  });
  const [turntable, setTurntable] = useState(false);

  // Three.js refs
  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const rendererRef = useRef(null);
  const controlsRef = useRef(null);
  const transformControlsRef = useRef(null);
  const transformHelperRef = useRef(null);
  const floorMatRef = useRef(null);
  const gridHelperRef = useRef(null);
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
  const groundSnapRef = useRef(groundSnap);
  const onSelectRef = useRef(onSelect);
  const onUpdateTransformRef = useRef(onUpdateItemTransform);

  useEffect(() => {
    itemsRef.current = items;
  }, [items]);

  useEffect(() => {
    selectedIdRef.current = selectedId;
  }, [selectedId]);

  useEffect(() => {
    renderModeRef.current = renderMode;
    wireframeRef.current = wireframe;
  }, [renderMode, wireframe]);

  useEffect(() => {
    groundSnapRef.current = groundSnap;
  }, [groundSnap]);

  useEffect(() => {
    onSelectRef.current = onSelect;
  }, [onSelect]);

  useEffect(() => {
    onUpdateTransformRef.current = onUpdateItemTransform;
  }, [onUpdateItemTransform]);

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

    // Optional snap grid helper
    const gridHelper = new THREE.GridHelper(10, 40, 0x64748b, 0x94a3b8);
    gridHelper.position.y = 0.001;
    gridHelper.visible = false;
    scene.add(gridHelper);
    gridHelperRef.current = gridHelper;

    // Shared procedural contact shadow disc for grounding objects
    const shadowTex = createContactShadowTexture();
    const shadowGeo = new THREE.PlaneGeometry(1.5, 1.5);
    const shadowMat = new THREE.MeshBasicMaterial({
      map: shadowTex,
      transparent: true,
      depthWrite: false,
    });
    contactShadowRef.current = { geo: shadowGeo, mat: shadowMat, tex: shadowTex };

    // Pointer click-to-select (ignoring orbit drags)
    let pointerDownPos = { x: 0, y: 0 };
    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2();

    const handlePointerDown = (e) => {
      pointerDownPos = { x: e.clientX, y: e.clientY };
    };

    const handlePointerUp = (e) => {
      if (isDraggingGizmoRef.current) return;
      const dx = e.clientX - pointerDownPos.x;
      const dy = e.clientY - pointerDownPos.y;
      if (Math.hypot(dx, dy) > 5) return;

      const rect = renderer.domElement.getBoundingClientRect();
      pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      raycaster.setFromCamera(pointerNdc, camera);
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

    renderer.domElement.addEventListener('pointerdown', handlePointerDown);
    renderer.domElement.addEventListener('pointerup', handlePointerUp);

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
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(animId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointerdown', handlePointerDown);
      renderer.domElement.removeEventListener('pointerup', handlePointerUp);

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

  // Sync TransformControls mode & Grid Snapping
  useEffect(() => {
    const tc = transformControlsRef.current;
    if (!tc) return;
    tc.setMode(transformMode);
    if (gridSnap) {
      tc.setTranslationSnap(0.25);
      tc.setRotationSnap(THREE.MathUtils.degToRad(15));
      tc.setScaleSnap(0.1);
    } else {
      tc.setTranslationSnap(null);
      tc.setRotationSnap(null);
      tc.setScaleSnap(null);
    }
    if (gridHelperRef.current) {
      gridHelperRef.current.visible = gridSnap;
    }
  }, [transformMode, gridSnap]);

  // Sync TransformControls attachment to selectedId & visibility
  useEffect(() => {
    const tc = transformControlsRef.current;
    const helper = transformHelperRef.current;
    if (!tc || !helper) return;

    const selectedItem = items.find((i) => i.id === selectedId);
    const isVisible = selectedItem ? selectedItem.visible !== false : false;

    if (selectedId && isVisible && loadedGroupsRef.current.has(selectedId)) {
      const targetGroup = loadedGroupsRef.current.get(selectedId);
      tc.attach(targetGroup);
      helper.visible = true;
    } else {
      tc.detach();
      helper.visible = false;
    }
  }, [selectedId, items]);

  // Sync Material mode & Wireframe across all placed objects
  useEffect(() => {
    for (const group of loadedGroupsRef.current.values()) {
      group.traverse((child) => {
        if (child.isMesh && !child.userData.isContactShadow) {
          applyMeshMaterial(child, renderMode, wireframe, STUDIO_CLAY_COLOR);
        }
      });
    }
  }, [renderMode, wireframe]);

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

        loadedObj.traverse((child) => {
          if (child.isMesh && child.geometry) {
            if (!child.geometry.attributes.normal) {
              child.geometry.computeVertexNormals();
            }
            child.castShadow = true;
            child.receiveShadow = true;
            applyMeshMaterial(
              child,
              renderModeRef.current,
              wireframeRef.current,
              STUDIO_CLAY_COLOR
            );
          }
        });

        const norm = computeGroundedTransform(loadedObj, 1.2);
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
      // Remove contact shadow discs from exported GLB
      const toRemove = [];
      cloned.traverse((child) => {
        if (child.userData?.isContactShadow) {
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

  const selectedItem = items.find((item) => item.id === selectedId);
  const focusRing =
    'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500';

  return (
    <div className="relative w-full h-[480px] lg:h-[540px] rounded-2xl overflow-hidden border border-slate-700/60 bg-slate-900 shadow-2xl flex flex-col">
      {/* 3D Canvas Container */}
      <div ref={containerRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

      {/* Loading Overlay */}
      {loadingCount > 0 && (
        <div className="absolute inset-0 bg-slate-900/50 backdrop-blur-sm flex flex-col items-center justify-center gap-3 z-20 pointer-events-none">
          <RefreshCw className="w-7 h-7 text-blue-500 animate-spin" />
          <p className="text-xs font-medium text-slate-100">Adding mesh to Studio...</p>
        </div>
      )}

      {/* Empty State Hint */}
      {items.length === 0 && loadingCount === 0 && (
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none z-10">
          <div className="px-4 py-3 rounded-xl bg-slate-900/85 border border-slate-700/80 backdrop-blur-md text-center max-w-xs shadow-lg">
            <p className="text-xs font-semibold text-slate-100">Studio Scene is Empty</p>
            <p className="text-[11px] text-slate-300 mt-1">
              Click <span className="text-blue-400 font-medium">Add to Studio</span> on any
              reconstructed mesh to compose a multi-object scene.
            </p>
          </div>
        </div>
      )}

      {/* Top Overlay: Scene Templates, Undo/Redo, Snapping, Export GLB, Clear */}
      <div className="absolute top-3 left-3 right-3 z-10 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        {/* Scene Template Selector */}
        <div
          role="group"
          aria-label="Scene templates"
          className="flex flex-wrap items-center gap-1 p-1 rounded-xl bg-slate-900/90 border border-slate-700/80 backdrop-blur-md shadow-lg pointer-events-auto"
        >
          <Sun className="w-3.5 h-3.5 text-amber-400 ml-1.5 mr-0.5" aria-hidden="true" />
          {Object.values(SCENE_TEMPLATES).map((preset) => {
            const active = template === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => onTemplateChange?.(preset.id)}
                aria-pressed={active}
                className={`px-2 py-1 rounded-lg text-[11px] font-medium transition-all ${focusRing} ${
                  active
                    ? 'bg-blue-600 text-white shadow'
                    : 'text-slate-300 hover:bg-slate-800'
                }`}
              >
                {preset.label}
              </button>
            );
          })}
        </div>

        {/* Right Top Controls: Undo/Redo, Ground/Grid Snap, Export GLB, Clear */}
        <div className="flex flex-wrap items-center gap-1 p-1 rounded-xl bg-slate-900/90 border border-slate-700/80 backdrop-blur-md shadow-lg pointer-events-auto">
          <button
            type="button"
            onClick={onUndo}
            disabled={!canUndo}
            aria-label="Undo"
            title="Undo (Ctrl/Cmd+Z)"
            className={`p-1.5 rounded-lg text-slate-300 hover:bg-slate-800 disabled:opacity-35 disabled:cursor-not-allowed transition-all ${focusRing}`}
          >
            <Undo2 className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={onRedo}
            disabled={!canRedo}
            aria-label="Redo"
            title="Redo (Ctrl/Cmd+Shift+Z)"
            className={`p-1.5 rounded-lg text-slate-300 hover:bg-slate-800 disabled:opacity-35 disabled:cursor-not-allowed transition-all ${focusRing}`}
          >
            <Redo2 className="w-3.5 h-3.5" aria-hidden="true" />
          </button>

          <div className="w-px h-4 bg-slate-700/80 mx-0.5" aria-hidden="true" />

          <button
            type="button"
            onClick={() => setGroundSnap((v) => !v)}
            aria-pressed={groundSnap}
            aria-label="Toggle ground snapping"
            title="Ground snapping (keep objects on floor)"
            className={`p-1.5 rounded-lg transition-all ${focusRing} ${
              groundSnap ? 'bg-blue-950/70 text-blue-400' : 'text-slate-400 hover:bg-slate-800'
            }`}
          >
            <ArrowDownToLine className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => setGridSnap((v) => !v)}
            aria-pressed={gridSnap}
            aria-label="Toggle grid snapping"
            title="Grid snapping (0.25m / 15°)"
            className={`p-1.5 rounded-lg transition-all ${focusRing} ${
              gridSnap ? 'bg-blue-950/70 text-blue-400' : 'text-slate-400 hover:bg-slate-800'
            }`}
          >
            <Grid className="w-3.5 h-3.5" aria-hidden="true" />
          </button>

          {items.length > 0 && (
            <>
              <div className="w-px h-4 bg-slate-700/80 mx-0.5" aria-hidden="true" />
              <button
                type="button"
                onClick={handleExportSceneGlb}
                disabled={exportingGlb}
                className={`px-2 py-1 rounded-lg text-[11px] font-medium text-slate-200 hover:bg-slate-800 flex items-center gap-1 transition-all ${focusRing}`}
                title="Export entire Studio scene as .GLB"
              >
                <FileDown className="w-3.5 h-3.5 text-blue-400" aria-hidden="true" />
                <span>{exportingGlb ? 'Exporting...' : 'Export GLB'}</span>
              </button>
              <button
                type="button"
                onClick={onClearAll}
                className={`p-1.5 rounded-lg text-slate-300 hover:text-red-300 hover:bg-slate-800 transition-all ${focusRing}`}
                aria-label="Clear scene"
                title="Clear all objects from Studio"
              >
                <Eraser className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </>
          )}
        </div>
      </div>

      {/* Bottom Compact Toolbar */}
      <div className="absolute bottom-3 left-3 right-3 z-10 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        {/* Left: Transform Tools + Duplicate + Delete */}
        <div className="flex items-center gap-1 p-1 rounded-xl bg-slate-900/90 border border-slate-700/80 backdrop-blur-md shadow-xl pointer-events-auto">
          <button
            type="button"
            onClick={() => setTransformMode('translate')}
            aria-pressed={transformMode === 'translate'}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all flex items-center gap-1 ${focusRing} ${
              transformMode === 'translate'
                ? 'bg-blue-600 text-white shadow'
                : 'text-slate-300 hover:bg-slate-800'
            }`}
          >
            <Move className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Move</span>
          </button>
          <button
            type="button"
            onClick={() => setTransformMode('rotate')}
            aria-pressed={transformMode === 'rotate'}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all flex items-center gap-1 ${focusRing} ${
              transformMode === 'rotate'
                ? 'bg-blue-600 text-white shadow'
                : 'text-slate-300 hover:bg-slate-800'
            }`}
          >
            <RotateCw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Rotate</span>
          </button>
          <button
            type="button"
            onClick={() => setTransformMode('scale')}
            aria-pressed={transformMode === 'scale'}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all flex items-center gap-1 ${focusRing} ${
              transformMode === 'scale'
                ? 'bg-blue-600 text-white shadow'
                : 'text-slate-300 hover:bg-slate-800'
            }`}
          >
            <Maximize2 className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Scale</span>
          </button>

          <div className="w-px h-5 bg-slate-700/80 mx-0.5" aria-hidden="true" />

          <button
            type="button"
            onClick={() => selectedId && onDuplicateItem?.(selectedId)}
            disabled={!selectedId}
            aria-label="Duplicate selected object"
            title="Duplicate selected object"
            className={`p-1.5 rounded-lg text-xs transition-all ${focusRing} ${
              selectedId
                ? 'text-slate-300 hover:bg-slate-800 hover:text-blue-300'
                : 'text-slate-600 cursor-not-allowed'
            }`}
          >
            <Copy className="w-4 h-4" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => selectedId && onRemoveItem?.(selectedId)}
            disabled={!selectedId}
            aria-label="Delete selected object"
            title="Delete selected object"
            className={`p-1.5 rounded-lg text-xs transition-all ${focusRing} ${
              selectedId
                ? 'text-red-400 hover:bg-red-950/60 hover:text-red-300'
                : 'text-slate-600 cursor-not-allowed'
            }`}
          >
            <Trash2 className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        {/* Right: Selected Badge, Material, Turntable, Save Image */}
        <div className="flex items-center gap-1 p-1 rounded-xl bg-slate-900/90 border border-slate-700/80 backdrop-blur-md shadow-xl pointer-events-auto">
          {selectedItem && (
            <>
              <span className="px-2 text-[11px] font-medium text-slate-200 flex items-center gap-1">
                <Layers className="w-3 h-3 text-blue-400" aria-hidden="true" />
                <span>{selectedItem.label}</span>
              </span>
              <div className="w-px h-5 bg-slate-700/80 mx-0.5" aria-hidden="true" />
            </>
          )}
          <button
            type="button"
            onClick={() => setWireframe((w) => !w)}
            aria-pressed={wireframe}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all flex items-center gap-1 ${focusRing} ${
              wireframe
                ? 'bg-blue-600 text-white shadow'
                : 'text-slate-300 hover:bg-slate-800'
            }`}
          >
            <Eye className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Wireframe</span>
          </button>
          <button
            type="button"
            onClick={() => setRenderMode('clay')}
            aria-pressed={renderMode === 'clay'}
            className={`px-2 py-1.5 rounded-lg text-xs font-medium transition-all ${focusRing} ${
              renderMode === 'clay'
                ? 'bg-slate-700 text-amber-200 font-semibold'
                : 'text-slate-400 hover:bg-slate-800'
            }`}
          >
            Clay
          </button>
          <button
            type="button"
            onClick={() => setRenderMode('shaded')}
            aria-pressed={renderMode === 'shaded'}
            className={`px-2 py-1.5 rounded-lg text-xs font-medium transition-all ${focusRing} ${
              renderMode === 'shaded'
                ? 'bg-slate-700 text-blue-300 font-semibold'
                : 'text-slate-400 hover:bg-slate-800'
            }`}
          >
            Shaded
          </button>

          <div className="w-px h-5 bg-slate-700/80 mx-0.5" aria-hidden="true" />

          <button
            type="button"
            onClick={() => setTurntable((t) => !t)}
            disabled={prefersReducedMotion}
            aria-pressed={turntable && !prefersReducedMotion}
            aria-label="Toggle turntable auto-rotate"
            title={
              prefersReducedMotion
                ? 'Turntable disabled (prefers-reduced-motion)'
                : 'Toggle turntable auto-rotate'
            }
            className={`p-1.5 rounded-lg text-xs transition-all ${focusRing} ${
              turntable && !prefersReducedMotion
                ? 'text-blue-400 bg-blue-950/60'
                : 'text-slate-400 hover:bg-slate-800 disabled:opacity-40 disabled:cursor-not-allowed'
            }`}
          >
            <RotateCw className="w-4 h-4" aria-hidden="true" />
          </button>

          <button
            type="button"
            onClick={handleSaveImage}
            aria-label="Save studio image as PNG"
            title="Save image (PNG)"
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700 flex items-center gap-1.5 transition-all ${focusRing}`}
          >
            <Camera className="w-3.5 h-3.5 text-blue-400" aria-hidden="true" />
            <span>Save image</span>
          </button>
        </div>
      </div>
    </div>
  );
}
