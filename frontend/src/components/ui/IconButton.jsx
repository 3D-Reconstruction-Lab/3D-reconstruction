import React from 'react';

export default function IconButton({
  icon: Icon,
  label,
  active = false,
  danger = false,
  disabled = false,
  onClick,
  title,
  size = 'sm', // 'xs' | 'sm' | 'md'
  className = '',
  children,
}) {
  const sizeCls =
    size === 'xs'
      ? 'h-[20px] px-1'
      : size === 'md'
      ? 'w-7 h-7'
      : 'h-[22px] px-1.5';

  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-pressed={active}
      aria-label={label || title}
      title={title || label}
      className={`${sizeCls} rounded-[var(--radius)] flex items-center justify-center gap-1 text-[11px] transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[var(--accent)] disabled:opacity-35 disabled:pointer-events-none ${
        active
          ? 'bg-[var(--accent)] text-white'
          : danger
          ? 'text-[var(--text-muted)] hover:text-[#f87171] hover:bg-[var(--bg-hover)]'
          : 'text-[var(--text-muted)] hover:text-[var(--text)] hover:bg-[var(--bg-hover)]'
      } ${className}`}
    >
      {Icon && <Icon className="w-3.5 h-3.5 flex-shrink-0" aria-hidden="true" />}
      {children}
    </button>
  );
}
