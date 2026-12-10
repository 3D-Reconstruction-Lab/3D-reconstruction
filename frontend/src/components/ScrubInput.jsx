import React, { useState, useRef, useEffect } from 'react';

export default function ScrubInput({
  label,
  value = 0,
  step = 0.05,
  precision = 2,
  min = -Infinity,
  max = Infinity,
  onChange,
  onCommit,
  ariaLabel,
}) {
  const [isEditing, setIsEditing] = useState(false);
  const [draft, setDraft] = useState(String(value));
  const inputRef = useRef(null);
  const dragRef = useRef({
    active: false,
    startX: 0,
    startVal: 0,
    moved: false,
    lastVal: 0,
  });

  useEffect(() => {
    if (!isEditing) {
      setDraft(Number(value).toFixed(precision));
    }
  }, [value, precision, isEditing]);

  useEffect(() => {
    if (isEditing && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [isEditing]);

  const clampAndRound = (v) => {
    const clamped = Math.min(max, Math.max(min, v));
    const factor = 10 ** precision;
    return Math.round(clamped * factor) / factor;
  };

  const handlePointerDown = (e) => {
    if (isEditing || e.button !== 0) return;
    e.preventDefault();
    dragRef.current = {
      active: true,
      startX: e.clientX,
      startVal: Number(value) || 0,
      moved: false,
      lastVal: Number(value) || 0,
    };

    const handlePointerMove = (moveEvent) => {
      if (!dragRef.current.active) return;
      const dx = moveEvent.clientX - dragRef.current.startX;
      if (Math.abs(dx) > 2) {
        dragRef.current.moved = true;
      }
      if (!dragRef.current.moved) return;
      const fine = moveEvent.shiftKey ? 0.1 : 1;
      const delta = (dx / 4) * step * fine;
      const next = clampAndRound(dragRef.current.startVal + delta);
      if (next !== dragRef.current.lastVal) {
        dragRef.current.lastVal = next;
        onChange?.(next, false);
      }
    };

    const handlePointerUp = () => {
      window.removeEventListener('pointermove', handlePointerMove);
      window.removeEventListener('pointerup', handlePointerUp);
      if (dragRef.current.active && dragRef.current.moved) {
        onCommit?.(dragRef.current.lastVal);
      }
      dragRef.current.active = false;
    };

    window.addEventListener('pointermove', handlePointerMove);
    window.addEventListener('pointerup', handlePointerUp);
  };

  const commitDraft = () => {
    const parsed = parseFloat(draft);
    setIsEditing(false);
    if (!Number.isNaN(parsed)) {
      const next = clampAndRound(parsed);
      onChange?.(next, true);
    }
  };

  if (isEditing) {
    return (
      <div className="h-[22px] flex items-center gap-1 bg-[var(--bg-input)] border border-[var(--accent)] rounded-[var(--radius)] px-1.5">
        <span className="text-[10px] font-mono text-[var(--text-muted)] select-none">{label}</span>
        <input
          ref={inputRef}
          type="number"
          step={step}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commitDraft}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              commitDraft();
            } else if (e.key === 'Escape') {
              setIsEditing(false);
              setDraft(Number(value).toFixed(precision));
            }
          }}
          aria-label={ariaLabel}
          className="w-full bg-transparent text-[11px] font-mono text-[var(--text)] focus:outline-none"
        />
      </div>
    );
  }

  return (
    <div
      role="spinbutton"
      aria-label={ariaLabel}
      aria-valuenow={value}
      tabIndex={0}
      onPointerDown={handlePointerDown}
      onDoubleClick={() => setIsEditing(true)}
      onKeyDown={(e) => {
        if (e.key === 'Enter') setIsEditing(true);
      }}
      title="Drag horizontally to scrub (Shift for fine) · Double-click to type"
      className="h-[22px] flex items-center justify-between gap-1 bg-[var(--bg-input)] hover:bg-[#222222] border border-[var(--border)] hover:border-[#383838] rounded-[var(--radius)] px-1.5 cursor-ew-resize select-none"
    >
      <span className="text-[10px] font-mono text-[var(--text-muted)]">{label}</span>
      <span className="text-[11px] font-mono text-[var(--text)] tabular-nums">
        {Number(value).toFixed(precision)}
      </span>
    </div>
  );
}
