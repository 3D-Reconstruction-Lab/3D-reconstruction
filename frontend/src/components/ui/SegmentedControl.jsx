import React from 'react';

export default function SegmentedControl({
  options = [],
  value,
  onChange,
  ariaLabel,
  className = '',
}) {
  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className={`inline-flex items-center bg-[var(--bg-input)] border border-[var(--border)] rounded-[var(--radius)] p-0.5 gap-0.5 ${className}`}
    >
      {options.map((opt) => {
        const active = value === opt.id;
        const Icon = opt.icon;
        return (
          <button
            key={opt.id}
            type="button"
            role="tab"
            aria-selected={active}
            disabled={opt.disabled}
            title={opt.title}
            onClick={() => onChange?.(opt.id)}
            className={`px-2 h-[20px] rounded-[2px] text-[11px] flex items-center gap-1 transition-colors whitespace-nowrap focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[var(--accent)] disabled:opacity-40 disabled:cursor-not-allowed ${
              active
                ? 'bg-[var(--accent)] text-white font-medium'
                : 'text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--bg-hover)]'
            }`}
          >
            {Icon && <Icon className="w-3 h-3 flex-shrink-0" aria-hidden="true" />}
            <span>{opt.label}</span>
            {opt.badge != null && (
              <span
                className={`text-[10px] font-mono px-1 rounded-[2px] ${
                  active ? 'bg-black/20 text-white' : 'bg-[var(--bg-panel)] text-[var(--text-muted)]'
                }`}
              >
                {opt.badge}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}
