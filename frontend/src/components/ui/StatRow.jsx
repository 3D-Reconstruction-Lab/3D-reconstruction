import React from 'react';

export default function StatRow({
  label,
  value,
  icon: Icon,
  valueClassName = 'text-[var(--text)]',
  className = '',
}) {
  return (
    <div
      className={`h-[24px] px-2.5 flex items-center justify-between gap-2 border-b border-[var(--border)] last:border-b-0 text-[11px] ${className}`}
    >
      <span className="flex items-center gap-1.5 text-[var(--text-muted)] truncate">
        {Icon && <Icon className="w-3 h-3 flex-shrink-0" aria-hidden="true" />}
        <span className="truncate">{label}</span>
      </span>
      <span className={`font-mono text-[11px] flex-shrink-0 ${valueClassName}`}>
        {value}
      </span>
    </div>
  );
}
