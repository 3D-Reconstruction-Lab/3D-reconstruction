import React from 'react';

export default function CraneLogo({ className = 'w-5 h-5' }) {
  return (
    <svg
      viewBox="0 0 64 56"
      fill="currentColor"
      aria-hidden="true"
      className={className}
    >
      {/* Upper head, beak, and diagonal neck */}
      <polygon points="4,42 28,10 46,10 58,20 34,20 14,42" />
      {/* Lower geometric wing/body */}
      <polygon points="24,42 40,24 40,52" />
    </svg>
  );
}
