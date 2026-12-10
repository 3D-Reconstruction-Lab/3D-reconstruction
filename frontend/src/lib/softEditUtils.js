import * as THREE from 'three';

/**
 * Compute soft-selection falloff weight in [0, 1] for distance `d` and `radius`.
 * @param {number} d
 * @param {number} radius
 * @param {'smooth'|'linear'|'sharp'} falloffType
 * @returns {number}
 */
export function computeFalloffWeight(d, radius, falloffType = 'smooth') {
  if (d >= radius || radius <= 1e-6) return 0;
  const t = d / radius;
  if (falloffType === 'linear') {
    return 1 - t;
  }
  if (falloffType === 'sharp') {
    const u = 1 - t;
    return u * u * u;
  }
  // Default 'smooth': (1 - (d/r)^2)^2
  const u = 1 - t * t;
  return u * u;
}

/**
 * Build a welded-vertex & surface-adjacency cache for a BufferGeometry.
 * Vertices sharing the same position (rounded to 1e-5) are grouped so seams never crack.
 * @param {THREE.BufferGeometry} geometry
 */
export function buildMeshEditCache(geometry) {
  const posAttr = geometry.attributes.position;
  const arr = posAttr.array;
  const vertCount = posAttr.count;

  const keyToGroup = new Map();
  const groupVertices = []; // groupId -> number[] of vertex indices
  const vertexToGroup = new Int32Array(vertCount);

  for (let i = 0; i < vertCount; i++) {
    const x = Math.round(arr[i * 3] * 1e5);
    const y = Math.round(arr[i * 3 + 1] * 1e5);
    const z = Math.round(arr[i * 3 + 2] * 1e5);
    const key = `${x},${y},${z}`;
    let gid = keyToGroup.get(key);
    if (gid === undefined) {
      gid = groupVertices.length;
      keyToGroup.set(key, gid);
      groupVertices.push([i]);
    } else {
      groupVertices[gid].push(i);
    }
    vertexToGroup[i] = gid;
  }

  const groupCount = groupVertices.length;
  const adjSets = Array.from({ length: groupCount }, () => new Set());

  const addTri = (a, b, c) => {
    const ga = vertexToGroup[a];
    const gb = vertexToGroup[b];
    const gc = vertexToGroup[c];
    if (ga !== gb) {
      adjSets[ga].add(gb);
      adjSets[gb].add(ga);
    }
    if (gb !== gc) {
      adjSets[gb].add(gc);
      adjSets[gc].add(gb);
    }
    if (gc !== ga) {
      adjSets[gc].add(ga);
      adjSets[ga].add(gc);
    }
  };

  if (geometry.index) {
    const idx = geometry.index.array;
    for (let i = 0; i + 2 < idx.length; i += 3) {
      addTri(idx[i], idx[i + 1], idx[i + 2]);
    }
  } else {
    for (let i = 0; i + 2 < vertCount; i += 3) {
      addTri(i, i + 1, i + 2);
    }
  }

  const adjacency = adjSets.map((s) => Int32Array.from(s));

  return {
    vertCount,
    groupCount,
    groupVertices,
    vertexToGroup,
    adjacency,
  };
}

/**
 * Compute per-group weights (Float32Array of length groupCount) from a basePositions array
 * and a local-space picked point, radius, falloffType, and connectedOnly flag.
 */
export function computeGroupWeights(
  cache,
  basePositions,
  pickedVertexIndex,
  pickedLocalPos,
  localRadius,
  falloffType,
  connectedOnly
) {
  const { groupCount, groupVertices, vertexToGroup, adjacency } = cache;
  const weights = new Float32Array(groupCount);
  const px = pickedLocalPos.x;
  const py = pickedLocalPos.y;
  const pz = pickedLocalPos.z;
  const r2 = localRadius * localRadius;

  if (connectedOnly) {
    const startGroup = vertexToGroup[pickedVertexIndex];
    const visited = new Uint8Array(groupCount);
    const queue = [startGroup];
    visited[startGroup] = 1;
    let head = 0;

    while (head < queue.length) {
      const gid = queue[head++];
      const repIdx = groupVertices[gid][0];
      const dx = basePositions[repIdx * 3] - px;
      const dy = basePositions[repIdx * 3 + 1] - py;
      const dz = basePositions[repIdx * 3 + 2] - pz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 >= r2) continue;

      const d = Math.sqrt(d2);
      weights[gid] = computeFalloffWeight(d, localRadius, falloffType);

      const neighbors = adjacency[gid];
      for (let i = 0; i < neighbors.length; i++) {
        const nid = neighbors[i];
        if (!visited[nid]) {
          visited[nid] = 1;
          queue.push(nid);
        }
      }
    }
  } else {
    for (let gid = 0; gid < groupCount; gid++) {
      const repIdx = groupVertices[gid][0];
      const dx = basePositions[repIdx * 3] - px;
      const dy = basePositions[repIdx * 3 + 1] - py;
      const dz = basePositions[repIdx * 3 + 2] - pz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < r2) {
        const d = Math.sqrt(d2);
        weights[gid] = computeFalloffWeight(d, localRadius, falloffType);
      }
    }
  }

  return weights;
}

/**
 * Update or initialize vertex colors on a geometry from group weights.
 * Disabled automatically for meshes > 200k vertices for performance.
 */
export function applyWeightVertexColors(geometry, cache, weights) {
  const vertCount = geometry.attributes.position.count;
  if (vertCount > 200000) return;

  let colorAttr = geometry.attributes.color;
  if (!colorAttr || colorAttr.count !== vertCount) {
    const colors = new Float32Array(vertCount * 3);
    colorAttr = new THREE.BufferAttribute(colors, 3);
    geometry.setAttribute('color', colorAttr);
  }

  const arr = colorAttr.array;
  if (!weights) {
    // Neutral clay/light gray when not hovering
    for (let i = 0; i < vertCount; i++) {
      arr[i * 3] = 0.85;
      arr[i * 3 + 1] = 0.85;
      arr[i * 3 + 2] = 0.85;
    }
  } else {
    const { groupCount, groupVertices } = cache;
    for (let gid = 0; gid < groupCount; gid++) {
      const w = weights[gid];
      let r, g, b;
      if (w <= 0) {
        r = 0.85;
        g = 0.85;
        b = 0.85;
      } else {
        // Blend from blue/amber (low weight) to bright orange/red (high weight)
        r = 0.85 + 0.15 * w;
        g = 0.85 - 0.55 * w;
        b = 0.85 - 0.78 * w;
      }
      const verts = groupVertices[gid];
      for (let k = 0; k < verts.length; k++) {
        const vi = verts[k];
        arr[vi * 3] = r;
        arr[vi * 3 + 1] = g;
        arr[vi * 3 + 2] = b;
      }
    }
  }
  colorAttr.needsUpdate = true;
}
