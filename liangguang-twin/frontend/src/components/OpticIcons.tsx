import React from 'react';
import type { ComponentType } from '../types';

const extensionSymbols: Partial<Record<ComponentType, string>> = {
  QPLATE: 'M12 3a9 9 0 1 0 .1 0M12 3c7 5-7 12 0 18M5 6c1 6 12 4 14 12',
  SLM: 'M3 4h18v16H3zM9 4v16m6-16v16M3 9h18M3 15h18',
  DOVE: 'M2 17l6-10h8l6 10zM2 12h5l5 4 5-4h5',
  OAM_SORTER: 'M2 12h6l7-7h7M8 12h14M8 12l7 7h7',
  DELAY_LINE: 'M2 15h4V6h10v5H9v8h12',
  EOM: 'M2 12h3q2-10 5 0t5 0 5 0h2M5 4h14M5 20h14',
  PULSE_SHAPER: 'M3 5v14m4-8v8m4-15v15m4-11v11m4-7v7M2 20h20',
  WDM: 'M2 12h6l3-5h11M8 12l3 5h11M14 4v6m4 4v6',
  SQUEEZER: 'M2 12h4c0-11 12-11 12 0s-12 11-12 0m3 2 6-4m3 2h4',
  HOMODYNE: 'M2 5l8 7-8 7M10 12l5-6h5m-10 6 5 6h5M17 4v4m0 8v4',
};
export function ComponentGlyph({
  type,
  size = 20,
}: {
  type: ComponentType;
  size?: number;
}) {
  const stroke = 1.6;
  const symbol = extensionSymbols[type];
  if (symbol) return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
    <path d={symbol} stroke="#7dd3fc" strokeWidth={stroke} strokeLinecap="round" strokeLinejoin="round" />
  </svg>;
  switch (type) {
    case 'PPKTP':
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <rect x="3" y="6" width="18" height="12" rx="2" stroke="#a855f7" strokeWidth={stroke} fill="rgba(168,85,247,0.14)" />
          <line x1="7.5" y1="6.5" x2="7.5" y2="17.5" stroke="#c084fc" strokeWidth="1.2" />
          <line x1="12" y1="6.5" x2="12" y2="17.5" stroke="#c084fc" strokeWidth="1.2" />
          <line x1="16.5" y1="6.5" x2="16.5" y2="17.5" stroke="#c084fc" strokeWidth="1.2" />
        </svg>
      );
    case 'DM':
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <line x1="5" y1="19" x2="19" y2="5" stroke="#a855f7" strokeWidth="2.2" strokeLinecap="round" />
          <line x1="5" y1="16" x2="16" y2="5" stroke="#38bdf8" strokeWidth="1.2" strokeDasharray="2 2" />
        </svg>
      );
    case 'IF':
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <rect x="9" y="4" width="6" height="16" rx="1" stroke="#34d399" strokeWidth={stroke} fill="rgba(52,211,153,0.16)" />
          <line x1="12" y1="4" x2="12" y2="20" stroke="#6ee7b7" strokeWidth="1" />
        </svg>
      );
    case 'BD':
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <polygon points="5,5 15,5 19,19 9,19" stroke="#38bdf8" strokeWidth={stroke} fill="rgba(56,189,248,0.13)" />
          <line x1="3" y1="9" x2="21" y2="9" stroke="#38bdf8" strokeWidth="1.1" />
          <path d="M7 9 L15 16 L21 16" stroke="#fb7185" strokeWidth="1.2" />
        </svg>
      );
    case 'HWP':
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <rect x="9.5" y="3.5" width="5" height="17" rx="1" stroke="#fbbf24" strokeWidth={stroke} fill="rgba(251,191,36,0.14)" />
          <line x1="6" y1="12" x2="18" y2="12" stroke="#fde68a" strokeWidth="1.3" />
        </svg>
      );
    case 'QWP':
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <rect x="10" y="4" width="4" height="16" rx="1" stroke="#fb923c" strokeWidth={stroke} fill="rgba(251,146,60,0.14)" />
          <circle cx="12" cy="12" r="2.2" stroke="#fed7aa" strokeWidth="1.2" />
        </svg>
      );
    case 'PBS':
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <rect x="5" y="5" width="14" height="14" rx="1.5" stroke="#60a5fa" strokeWidth={stroke} fill="rgba(96,165,250,0.12)" />
          <line x1="5.5" y1="18.5" x2="18.5" y2="5.5" stroke="#93c5fd" strokeWidth="1.5" />
          <circle cx="12" cy="12" r="1.6" fill="#fb7185" />
        </svg>
      );
    case 'BS':
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <rect x="5" y="5" width="14" height="14" rx="1.5" stroke="#94a3b8" strokeWidth={stroke} fill="rgba(148,163,184,0.12)" />
          <line x1="5.5" y1="18.5" x2="18.5" y2="5.5" stroke="#e2e8f0" strokeWidth="1.4" strokeDasharray="2.5 2" />
        </svg>
      );
    case 'MIRROR':
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <line x1="5" y1="19" x2="19" y2="5" stroke="#e2e8f0" strokeWidth="2.4" strokeLinecap="round" />
          <line x1="8" y1="20" x2="20" y2="8" stroke="#64748b" strokeWidth="1.3" strokeDasharray="2 2" />
        </svg>
      );
    case 'LENS':
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <path d="M12 3.5 C15.8 7.5 15.8 16.5 12 20.5 C8.2 16.5 8.2 7.5 12 3.5 Z" stroke="#38bdf8" strokeWidth={stroke} fill="rgba(56,189,248,0.14)" />
        </svg>
      );
    case 'FC':
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <path d="M5 7 L14 7 L19 10 L19 14 L14 17 L5 17 Z" stroke="#94a3b8" strokeWidth={stroke} fill="rgba(148,163,184,0.14)" />
          <line x1="9" y1="7" x2="9" y2="17" stroke="#64748b" strokeWidth="1.2" />
        </svg>
      );
    case 'SMF':
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <path d="M3 12 H7 C7 7.5 11.5 6 12 12 C12.5 18 17 16.5 17 12 H21" stroke="#facc15" strokeWidth="1.8" strokeLinecap="round" />
          <circle cx="12" cy="12" r="4.5" stroke="rgba(250,204,21,0.45)" strokeWidth="1.2" />
        </svg>
      );
    case 'APD':
      return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <path d="M6 5 H13 A7 7 0 0 1 13 19 H6 Z" stroke="#34d399" strokeWidth={stroke} fill="rgba(52,211,153,0.16)" />
          <line x1="11" y1="9" x2="11" y2="15" stroke="#6ee7b7" strokeWidth="1.4" />
        </svg>
      );
  }
}

export function IconBench({ size = 15 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <rect x="2.5" y="3.5" width="15" height="13" rx="2" stroke="currentColor" strokeWidth="1.5" />
      <circle cx="6.5" cy="7.5" r="1" fill="currentColor" />
      <circle cx="13.5" cy="7.5" r="1" fill="currentColor" />
      <path d="M4.5 12.5 H15.5" stroke="currentColor" strokeWidth="1.4" />
    </svg>
  );
}

export function IconCurriculum({ size = 15 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path d="M3.5 5.5 H16.5 M3.5 10 H16.5 M3.5 14.5 H11.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  );
}

export function IconTrajectory({ size = 15 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <circle cx="4.5" cy="14" r="2" stroke="currentColor" strokeWidth="1.5" />
      <circle cx="10" cy="6.5" r="2" stroke="currentColor" strokeWidth="1.5" />
      <circle cx="15.5" cy="11.5" r="2" stroke="currentColor" strokeWidth="1.5" />
      <path d="M6 12.6 L8.6 8.2 M11.5 7.9 L14.1 10.2" stroke="currentColor" strokeWidth="1.4" />
    </svg>
  );
}

export function IconBenchmark({ size = 15 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <rect x="3" y="11" width="3.5" height="6" rx="0.8" stroke="currentColor" strokeWidth="1.4" />
      <rect x="8.25" y="7" width="3.5" height="10" rx="0.8" stroke="currentColor" strokeWidth="1.4" />
      <rect x="13.5" y="3.5" width="3.5" height="13.5" rx="0.8" stroke="currentColor" strokeWidth="1.4" />
    </svg>
  );
}

export function IconLock({ size = 11 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="3.5" y="7" width="9" height="6.5" rx="1.2" stroke="currentColor" strokeWidth="1.4" />
      <path d="M5.5 7 V5 A2.5 2.5 0 0 1 10.5 5 V7" stroke="currentColor" strokeWidth="1.4" />
    </svg>
  );
}

export function IconWave({ size = 14 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path d="M2 10 Q5.5 3.5 9 10 T16 10 T18 10" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
    </svg>
  );
}

export function IconValidate({ size = 15 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path d="M10 2.5 L16 5 V10.2 C16 14 13.4 16.7 10 17.8 C6.6 16.7 4 14 4 10.2 V5 L10 2.5 Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
      <path d="M7.2 10.2 L9.2 12.2 L13 8.2" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function IconOptics({ size = 15 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path d="M2.5 10 C6 5.2 14 5.2 17.5 10 C14 14.8 6 14.8 2.5 10 Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
      <circle cx="10" cy="10" r="2.4" stroke="currentColor" strokeWidth="1.5" />
    </svg>
  );
}

export function IconExplore() {
  return <svg width="15" height="15" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
    <path d="M2 10h6l6-6m-6 6 6 6" /><circle cx="15.5" cy="3.5" r="2" /><circle cx="15.5" cy="16.5" r="2" />
  </svg>;
}
