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
export function applyMeshMaterial(
  mesh,
  mode,
  isWireframe,
  clayColor = 0xd8d4cc,
  useVertexColors = false
) {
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
      color: useVertexColors ? 0xffffff : 0x3b82f6,
      roughness: 0.35,
      metalness: 0.45,
      flatShading: false,
      wireframe: isWireframe,
      vertexColors: useVertexColors,
      side: THREE.DoubleSide,
    });
  } else if (mode === 'flat') {
    mat = new THREE.MeshStandardMaterial({
      color: useVertexColors ? 0xffffff : clayColor,
      roughness: 0.85,
      metalness: 0.0,
      flatShading: true,
      wireframe: isWireframe,
      vertexColors: useVertexColors,
      side: THREE.DoubleSide,
    });
  } else {
    // Default: Clean Clay Material
    mat = new THREE.MeshStandardMaterial({
      color: useVertexColors ? 0xffffff : clayColor,
      roughness: 0.85,
      metalness: 0.0,
      flatShading: false,
      wireframe: isWireframe,
      vertexColors: useVertexColors,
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
 * Ensure consistent outward-facing triangle winding on an indexed BufferGeometry
 * so computeVertexNormals() produces smooth shading without stripes or black speckles.
 * @param {THREE.BufferGeometry} geometry
 */
export function fixConsistentWinding(geometry) {
  if (!geometry || !geometry.index || !geometry.attributes.position) return;
  const idx = geometry.index.array;
  const pos = geometry.attributes.position.array;
  const triCount = Math.floor(idx.length / 3);
  if (triCount === 0 || triCount > 50000) return;

  // Map undirected edge -> [{ tri, a, b }] where a->b is directed edge in tri
  const edgeMap = new Map();
  for (let t = 0; t < triCount; t++) {
    const i0 = idx[t * 3];
    const i1 = idx[t * 3 + 1];
    const i2 = idx[t * 3 + 2];
    const edges = [
      [i0, i1],
      [i1, i2],
      [i2, i0],
    ];
    for (let e = 0; e < 3; e++) {
      const a = edges[e][0];
      const b = edges[e][1];
      const key = a < b ? `${a}_${b}` : `${b}_${a}`;
      let list = edgeMap.get(key);
      if (!list) {
        list = [];
        edgeMap.set(key, list);
      }
      list.push({ t, a, b });
    }
  }

  // BFS to make adjacent triangles agree on opposite directed edges
  const visited = new Uint8Array(triCount);
  for (let start = 0; start < triCount; start++) {
    if (visited[start]) continue;
    visited[start] = 1;
    const queue = [start];
    let head = 0;
    while (head < queue.length) {
      const t = queue[head++];
      const i0 = idx[t * 3];
      const i1 = idx[t * 3 + 1];
      const i2 = idx[t * 3 + 2];
      const edges = [
        [i0, i1],
        [i1, i2],
        [i2, i0],
      ];
      for (let e = 0; e < 3; e++) {
        const a = edges[e][0];
        const b = edges[e][1];
        const key = a < b ? `${a}_${b}` : `${b}_${a}`;
        const neighbors = edgeMap.get(key);
        if (!neighbors) continue;
        for (let n = 0; n < neighbors.length; n++) {
          const nb = neighbors[n];
          if (nb.t === t || visited[nb.t]) continue;
          visited[nb.t] = 1;
          // If neighbor traverses the edge in the SAME direction (a->b), flip it
          if (nb.a === a && nb.b === b) {
            const nt = nb.t * 3;
            const tmp = idx[nt + 1];
            idx[nt + 1] = idx[nt + 2];
            idx[nt + 2] = tmp;
            // Update edgeMap records for flipped triangle's edges
            for (const keyUpdate of [
              idx[nt] < idx[nt + 1] ? `${idx[nt]}_${idx[nt + 1]}` : `${idx[nt + 1]}_${idx[nt]}`,
              idx[nt + 1] < idx[nt + 2] ? `${idx[nt + 1]}_${idx[nt + 2]}` : `${idx[nt + 2]}_${idx[nt + 1]}`,
              idx[nt + 2] < idx[nt] ? `${idx[nt + 2]}_${idx[nt]}` : `${idx[nt]}_${idx[nt + 2]}`,
            ]) {
              const lst = edgeMap.get(keyUpdate);
              if (lst) {
                for (let k = 0; k < lst.length; k++) {
                  if (lst[k].t === nb.t) {
                    const oldA = lst[k].a;
                    lst[k].a = lst[k].b;
                    lst[k].b = oldA;
                  }
                }
              }
            }
          }
          queue.push(nb.t);
        }
      }
    }
  }

  // Check global signed volume; if negative, flip all triangles so normals point outward
  let signedVol = 0;
  for (let t = 0; t < triCount; t++) {
    const i0 = idx[t * 3] * 3;
    const i1 = idx[t * 3 + 1] * 3;
    const i2 = idx[t * 3 + 2] * 3;
    const ax = pos[i0], ay = pos[i0 + 1], az = pos[i0 + 2];
    const bx = pos[i1], by = pos[i1 + 1], bz = pos[i1 + 2];
    const cx = pos[i2], cy = pos[i2 + 1], cz = pos[i2 + 2];
    signedVol +=
      ax * (by * cz - bz * cy) +
      ay * (bz * cx - bx * cz) +
      az * (bx * cy - by * cx);
  }
  if (signedVol < 0) {
    for (let t = 0; t < triCount; t++) {
      const nt = t * 3;
      const tmp = idx[nt + 1];
      idx[nt + 1] = idx[nt + 2];
      idx[nt + 2] = tmp;
    }
  }
  geometry.index.needsUpdate = true;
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
