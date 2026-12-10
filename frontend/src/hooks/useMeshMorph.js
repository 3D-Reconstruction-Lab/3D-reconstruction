import { useEffect, useRef, useState } from 'react';

/**
 * Smoothly animate a numeric value toward `target` over `durationMs` (ease-out cubic).
 */
export function useSmoothValue(target, durationMs = 300) {
  const [value, setValue] = useState(target);
  const currentRef = useRef(target);
  const rafRef = useRef(null);

  useEffect(() => {
    const startVal = currentRef.current;
    if (Math.abs(target - startVal) < 1e-4) {
      currentRef.current = target;
      setValue(target);
      return;
    }

    const startTime = performance.now();
    const tick = (now) => {
      const elapsed = now - startTime;
      const rawT = Math.min(1, elapsed / durationMs);
      const eased = 1 - Math.pow(1 - rawT, 3);
      const next = startVal + (target - startVal) * eased;
      currentRef.current = next;
      setValue(next);
      if (rawT < 1) {
        rafRef.current = requestAnimationFrame(tick);
      }
    };
    rafRef.current = requestAnimationFrame(tick);

    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [target, durationMs]);

  return value;
}

/**
 * Animate an Object3D's scale from `fromFactor * targetScale` to `targetScale` over `durationMs`.
 */
export function animateMeshArrival(object3D, targetScale, durationMs = 300, fromFactor = 0.82) {
  if (!object3D) return () => {};
  let rafId = null;
  const startTime = performance.now();
  object3D.scale.setScalar(targetScale * fromFactor);

  const tick = (now) => {
    const t = Math.min(1, (now - startTime) / durationMs);
    const eased = 1 - Math.pow(1 - t, 3);
    const s = targetScale * (fromFactor + (1 - fromFactor) * eased);
    object3D.scale.setScalar(s);
    if (t < 1) {
      rafId = requestAnimationFrame(tick);
    }
  };
  rafId = requestAnimationFrame(tick);

  return () => {
    if (rafId) cancelAnimationFrame(rafId);
  };
}

/**
 * Build a nearest-vertex mapping from a coarser stage geometry to a finer stage geometry
 * so scrubbing between Stage 1 -> 2 -> 3 morphs vertices smoothly.
 */
export function buildStageMorphMapping(coarseGeo, fineGeo) {
  const cAttr = coarseGeo?.attributes?.position;
  const fAttr = fineGeo?.attributes?.position;
  if (!cAttr || !fAttr) return null;

  const cArr = cAttr.array;
  const fArr = fAttr.array;
  const cCount = cAttr.count;
  const fCount = fAttr.count;
  const nearestIdx = new Int32Array(fCount);

  for (let i = 0; i < fCount; i++) {
    const fx = fArr[i * 3];
    const fy = fArr[i * 3 + 1];
    const fz = fArr[i * 3 + 2];
    let bestJ = 0;
    let bestD2 = Infinity;
    for (let j = 0; j < cCount; j++) {
      const dx = fx - cArr[j * 3];
      const dy = fy - cArr[j * 3 + 1];
      const dz = fz - cArr[j * 3 + 2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestJ = j;
      }
    }
    nearestIdx[i] = bestJ;
  }

  return {
    coarsePos: new Float32Array(cArr),
    finePos: new Float32Array(fArr),
    nearestIdx,
  };
}

/**
 * Apply interpolated vertex positions for morph factor `t` in [0, 1] onto `targetGeo`.
 */
export function applyMorphBlend(targetGeo, mapping, t) {
  if (!targetGeo || !mapping) return;
  const posAttr = targetGeo.attributes.position;
  if (!posAttr || posAttr.count !== mapping.nearestIdx.length) return;
  const arr = posAttr.array;
  const { coarsePos, finePos, nearestIdx } = mapping;
  const invT = 1 - t;

  for (let i = 0; i < nearestIdx.length; i++) {
    const ci = nearestIdx[i] * 3;
    const fi = i * 3;
    arr[fi] = coarsePos[ci] * invT + finePos[fi] * t;
    arr[fi + 1] = coarsePos[ci + 1] * invT + finePos[fi + 1] * t;
    arr[fi + 2] = coarsePos[ci + 2] * invT + finePos[fi + 2] * t;
  }
  posAttr.needsUpdate = true;
  targetGeo.computeVertexNormals();
}

/**
 * Shared pointer-tracked morph/orbit animation helper used by LandingPage.
 */
export function createPointerMorphController(container, group, cageMesh, renderer, scene, camera) {
  let targetRotX = 0.2;
  let targetRotY = 0;

  const handlePointerMove = (e) => {
    const rect = container.getBoundingClientRect();
    const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    const ny = ((e.clientY - rect.top) / rect.height) * 2 - 1;
    targetRotY = nx * 0.45;
    targetRotX = 0.2 + ny * 0.25;
  };
  container.addEventListener('pointermove', handlePointerMove);

  const prefersReduced =
    typeof window !== 'undefined' &&
    window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

  let animId = null;
  let spin = 0;
  const animate = () => {
    animId = requestAnimationFrame(animate);
    if (!prefersReduced) spin += 0.0035;
    group.rotation.y += (spin + targetRotY - group.rotation.y) * 0.05;
    group.rotation.x += (targetRotX - group.rotation.x) * 0.05;
    if (cageMesh) cageMesh.rotation.y = -spin * 0.4;
    renderer.render(scene, camera);
  };
  animate();

  return () => {
    if (animId) cancelAnimationFrame(animId);
    container.removeEventListener('pointermove', handlePointerMove);
  };
}
