import React, { useImperativeHandle, useRef, forwardRef } from 'react';
import * as THREE from 'three';

const AXES = [
  { id: '+x', label: 'X', dir: new THREE.Vector3(1, 0, 0), color: '#e64553', positive: true },
  { id: '-x', label: '-X', dir: new THREE.Vector3(-1, 0, 0), color: '#e64553', positive: false },
  { id: '+y', label: 'Y', dir: new THREE.Vector3(0, 1, 0), color: '#88c043', positive: true },
  { id: '-y', label: '-Y', dir: new THREE.Vector3(0, -1, 0), color: '#88c043', positive: false },
  { id: '+z', label: 'Z', dir: new THREE.Vector3(0, 0, 1), color: '#4c8bf5', positive: true },
  { id: '-z', label: '-Z', dir: new THREE.Vector3(0, 0, -1), color: '#4c8bf5', positive: false },
];

const SIZE = 76;
const CENTER = SIZE / 2;
const RADIUS = 25;

const AxisGizmo = forwardRef(function AxisGizmo({ onSnapAxis }, ref) {
  const groupRef = useRef(null);
  const itemsRef = useRef({});
  const invQuatRef = useRef(new THREE.Quaternion());
  const tmpVecRef = useRef(new THREE.Vector3());

  useImperativeHandle(ref, () => ({
    update(cameraQuaternion) {
      if (!groupRef.current) return;
      const invQuat = invQuatRef.current.copy(cameraQuaternion).invert();
      const tmp = tmpVecRef.current;

      const projected = AXES.map((ax) => {
        tmp.copy(ax.dir).applyQuaternion(invQuat);
        return {
          ...ax,
          px: CENTER + tmp.x * RADIUS,
          py: CENTER - tmp.y * RADIUS,
          pz: tmp.z,
        };
      });

      projected.sort((a, b) => a.pz - b.pz);

      for (const item of projected) {
        const el = itemsRef.current[item.id];
        if (!el) continue;
        if (el.line) {
          el.line.setAttribute('x2', item.px.toFixed(1));
          el.line.setAttribute('y2', item.py.toFixed(1));
        }
        if (el.circle) {
          el.circle.setAttribute('cx', item.px.toFixed(1));
          el.circle.setAttribute('cy', item.py.toFixed(1));
          el.circle.setAttribute('opacity', item.pz < -0.15 ? '0.45' : '1');
        }
        if (el.text) {
          el.text.setAttribute('x', item.px.toFixed(1));
          el.text.setAttribute('y', (item.py + 3.2).toFixed(1));
          el.text.setAttribute('opacity', item.pz < -0.15 ? '0.55' : '1');
        }
        if (el.group && groupRef.current) {
          groupRef.current.appendChild(el.group);
        }
      }
    },
  }));

  return (
    <div
      className="select-none pointer-events-auto"
      title="Click an axis to align view"
      style={{ width: SIZE, height: SIZE }}
    >
      <svg width={SIZE} height={SIZE} viewBox={`0 0 ${SIZE} ${SIZE}`} className="overflow-visible">
        <circle
          cx={CENTER}
          cy={CENTER}
          r={RADIUS + 10}
          fill="rgba(26, 26, 26, 0.45)"
          stroke="rgba(255, 255, 255, 0.08)"
          strokeWidth="1"
        />
        <g ref={groupRef}>
          {AXES.map((ax) => (
            <g
              key={ax.id}
              ref={(node) => {
                if (!itemsRef.current[ax.id]) itemsRef.current[ax.id] = {};
                itemsRef.current[ax.id].group = node;
              }}
              onClick={(e) => {
                e.stopPropagation();
                onSnapAxis?.(ax.dir.clone());
              }}
              className="cursor-pointer"
            >
              {ax.positive && (
                <line
                  ref={(node) => {
                    if (!itemsRef.current[ax.id]) itemsRef.current[ax.id] = {};
                    itemsRef.current[ax.id].line = node;
                  }}
                  x1={CENTER}
                  y1={CENTER}
                  x2={CENTER}
                  y2={CENTER}
                  stroke={ax.color}
                  strokeWidth="2"
                  strokeLinecap="round"
                />
              )}
              <circle
                ref={(node) => {
                  if (!itemsRef.current[ax.id]) itemsRef.current[ax.id] = {};
                  itemsRef.current[ax.id].circle = node;
                }}
                cx={CENTER}
                cy={CENTER}
                r={ax.positive ? 7.5 : 5.5}
                fill={ax.positive ? ax.color : '#2b2b2b'}
                stroke={ax.color}
                strokeWidth={ax.positive ? 0 : 1.5}
              />
              {ax.positive && (
                <text
                  ref={(node) => {
                    if (!itemsRef.current[ax.id]) itemsRef.current[ax.id] = {};
                    itemsRef.current[ax.id].text = node;
                  }}
                  x={CENTER}
                  y={CENTER}
                  textAnchor="middle"
                  fill="#111111"
                  fontSize="9"
                  fontWeight="700"
                  fontFamily="Inter, system-ui, sans-serif"
                  style={{ pointerEvents: 'none' }}
                >
                  {ax.label}
                </text>
              )}
            </g>
          ))}
        </g>
      </svg>
    </div>
  );
});

export default AxisGizmo;
