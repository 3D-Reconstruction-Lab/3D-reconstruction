import React from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';

export default function PanelHeader({
  title,
  icon: Icon,
  collapsible = false,
  isOpen = true,
  onToggle,
  right,
  className = '',
}) {
  const titleNode = (
    <span className="flex items-center gap-1.5 text-[12px] font-medium text-[var(--text)] truncate">
      {collapsible &&
        (isOpen ? (
          <ChevronDown className="w-3 h-3 text-[var(--text-muted)] flex-shrink-0" aria-hidden="true" />
        ) : (
          <ChevronRight className="w-3 h-3 text-[var(--text-muted)] flex-shrink-0" aria-hidden="true" />
        ))}
      {Icon && <Icon className="w-3.5 h-3.5 text-[var(--accent)] flex-shrink-0" aria-hidden="true" />}
      <span className="truncate">{title}</span>
    </span>
  );

  return (
    <div
      className={`h-7 px-2.5 bg-[var(--bg-header)] border-b border-[var(--border)] flex items-center justify-between gap-2 flex-shrink-0 ${className}`}
    >
      {collapsible ? (
        <button
          type="button"
          onClick={onToggle}
          className="flex items-center min-w-0 text-left hover:text-white focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[var(--accent)] rounded-[var(--radius)]"
        >
          {titleNode}
        </button>
      ) : (
        <div className="flex items-center min-w-0">{titleNode}</div>
      )}
      {right && <div className="flex items-center gap-1 flex-shrink-0">{right}</div>}
    </div>
  );
}
