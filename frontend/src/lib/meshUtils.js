import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';

/**
 * Load a 3D mesh from GLB (primary) with fallback to OBJ.
 * @param {string|null} primaryGlb
 * @param {string|null} primaryObj
 * @returns {Promise<THREE.Object3D>}
 */
export function loadModelObject(primaryGlb, primaryObj) {
  return new Promise((resolve, reject) => {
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
}

/**
 * Create and apply a material matching the viewer's render modes.
 * Disposes the previous material on the mesh if present.
 * @param {THREE.Mesh} mesh
 * @param {'clay'|'shaded'|'flat'|'normal'} mode
 * @param {boolean} isWireframe
 */
export function applyMeshMaterial(mesh, mode, isWireframe, clayColor = 0xd8d4cc) {
  if (mesh.material) {
    if (Array.isArray(mesh.material)) {
      mesh.material.forEach((m) => m.dispose());
    } else {
      mesh.material.dispose();
    }
  }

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
      color: clayColor,
      roughness: 0.85,
      metalness: 0.0,
      flatShading: true,
      wireframe: isWireframe,
      side: THREE.DoubleSide,
    });
  } else {
    // Default: Clean Clay Material
    mat = new THREE.MeshStandardMaterial({
      color: clayColor,
      roughness: 0.85,
      metalness: 0.0,
      flatShading: false,
      wireframe: isWireframe,
      side: THREE.DoubleSide,
    });
  }
  mesh.material = mat;
}

/**
 * Dispose all geometries and materials inside an Object3D subtree.
 * @param {THREE.Object3D} object3D
 */
export function disposeObject3D(object3D) {
  if (!object3D) return;
  object3D.traverse((child) => {
    if (child.userData?.isContactShadow) return;
    if (child.geometry) {
      child.geometry.dispose();
    }
    if (child.material) {
      if (Array.isArray(child.material)) {
        child.material.forEach((m) => m.dispose());
      } else {
        child.material.dispose();
      }
    }
  });
}

/**
 * Compute uniform scale and grounded position so the object's largest
 * dimension fits `targetSize`, centered in X/Z, with min.y resting on y = 0.
 * @param {THREE.Object3D} object3D
 * @param {number} targetSize
 */
export function computeGroundedTransform(object3D, targetSize = 1.2) {
  object3D.updateMatrixWorld(true);
  const bbox = new THREE.Box3().setFromObject(object3D);
  const size = bbox.getSize(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z);
  const scale = targetSize / (maxDim || 1);
  const scaledMinY = bbox.min.y * scale;
  const center = bbox.getCenter(new THREE.Vector3()).multiplyScalar(scale);
  return {
    scale,
    position: new THREE.Vector3(-center.x, -scaledMinY, -center.z),
  };
}

/**
 * Re-snap an object's world bounding box bottom to `floorY` so it never floats or sinks.
 * @param {THREE.Object3D} object3D
 * @param {number} floorY
 */
export function snapObjectToFloor(object3D, floorY = 0) {
  if (!object3D) return;
  object3D.updateMatrixWorld(true);
  const bbox = new THREE.Box3().setFromObject(object3D);
  if (!bbox.isEmpty()) {
    object3D.position.y -= bbox.min.y - floorY;
    object3D.updateMatrixWorld(true);
  }
}
