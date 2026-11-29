'use client';

import React from 'react';

/**
 * Inline SVG icon set.
 *
 * Drawn on a 24×24 grid with a 1.6px stroke so the weight matches the
 * 1px hairlines of the worksheet layout. Icons inherit `currentColor`.
 */

export type IconName =
  | 'shield'
  | 'upload'
  | 'image'
  | 'video'
  | 'audio'
  | 'chart'
  | 'pulse'
  | 'alert'
  | 'download'
  | 'file'
  | 'code'
  | 'check'
  | 'x'
  | 'cpu'
  | 'clock'
  | 'activity'
  | 'layers'
  | 'target'
  | 'play'
  | 'scan'
  | 'sparkles'
  | 'search'
  | 'info'
  | 'terminal'
  | 'refresh';

const PATHS: Record<IconName, JSX.Element> = {
  shield: (
    <path d="M12 2.5 4.5 5.6v5.7c0 4.6 3.1 8.9 7.5 10.2 4.4-1.3 7.5-5.6 7.5-10.2V5.6L12 2.5Z" />
  ),
  upload: (
    <>
      <path d="M12 15.5V4" />
      <path d="m7.5 8 4.5-4.5L16.5 8" />
      <path d="M4 16.5v2A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5v-2" />
    </>
  ),
  image: (
    <>
      <rect x="3" y="4.5" width="18" height="15" rx="2" />
      <circle cx="8.5" cy="10" r="1.5" />
      <path d="m3.5 17 4.8-4.4a1.6 1.6 0 0 1 2.2 0L15 17" />
      <path d="m14 14.2 1.7-1.5a1.6 1.6 0 0 1 2.2 0l2.6 2.4" />
    </>
  ),
  video: (
    <>
      <rect x="2.5" y="5.5" width="13" height="13" rx="2" />
      <path d="m15.5 10.5 4.3-2.8a.8.8 0 0 1 1.2.7v7.2a.8.8 0 0 1-1.2.7l-4.3-2.8" />
    </>
  ),
  audio: (
    <>
      <path d="M4 10v4" />
      <path d="M8 7v10" />
      <path d="M12 4.5v15" />
      <path d="M16 8v8" />
      <path d="M20 10.5v3" />
    </>
  ),
  chart: (
    <>
      <path d="M4 20V10" />
      <path d="M10 20V4" />
      <path d="M16 20v-7" />
      <path d="M21.5 20h-19" />
    </>
  ),
  pulse: <path d="M2.5 12h4l2.5-7 4 14 2.5-7h6" />,
  alert: (
    <>
      <path d="M12 3.5 2.8 19.5h18.4L12 3.5Z" />
      <path d="M12 10v4.2" />
      <path d="M12 17.2h.01" />
    </>
  ),
  download: (
    <>
      <path d="M12 4v12" />
      <path d="m7.5 11.5 4.5 4.5 4.5-4.5" />
      <path d="M4 18.5V19a1.5 1.5 0 0 0 1.5 1.5h13A1.5 1.5 0 0 0 20 19v-.5" />
    </>
  ),
  file: (
    <>
      <path d="M13.5 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8.5L13.5 3Z" />
      <path d="M13.5 3v5.5H19" />
    </>
  ),
  code: (
    <>
      <path d="m8.5 8.5-4 3.5 4 3.5" />
      <path d="m15.5 8.5 4 3.5-4 3.5" />
      <path d="m13.5 5-3 14" />
    </>
  ),
  check: <path d="m5 12.5 4.5 4.5L19 7" />,
  x: (
    <>
      <path d="M6 6l12 12" />
      <path d="M18 6 6 18" />
    </>
  ),
  cpu: (
    <>
      <rect x="7" y="7" width="10" height="10" rx="1.5" />
      <path d="M10 3v3M14 3v3M10 18v3M14 18v3M3 10h3M3 14h3M18 10h3M18 14h3" />
    </>
  ),
  clock: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M12 7.5V12l3 1.8" />
    </>
  ),
  activity: <path d="M3 12h4l2.5-7 4 14 2.5-7h5" />,
  layers: (
    <>
      <path d="m12 3 9 4.8-9 4.8-9-4.8L12 3Z" />
      <path d="m3 12.5 9 4.8 9-4.8" />
      <path d="m3 16.9 9 4.8 9-4.8" />
    </>
  ),
  target: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <circle cx="12" cy="12" r="4.5" />
      <circle cx="12" cy="12" r="1" />
    </>
  ),
  play: <path d="M7 4.5 19 12 7 19.5v-15Z" />,
  scan: (
    <>
      <path d="M4 8V5.5A1.5 1.5 0 0 1 5.5 4H8" />
      <path d="M16 4h2.5A1.5 1.5 0 0 1 20 5.5V8" />
      <path d="M20 16v2.5a1.5 1.5 0 0 1-1.5 1.5H16" />
      <path d="M8 20H5.5A1.5 1.5 0 0 1 4 18.5V16" />
      <path d="M4 12h16" />
    </>
  ),
  sparkles: (
    <>
      <path d="m12 3 1.9 4.8L18.7 9.7l-4.8 1.9L12 16.5l-1.9-4.9L5.3 9.7l4.8-1.9L12 3Z" />
      <path d="M19 16l.8 2 2 .8-2 .8-.8 2-.8-2-2-.8 2-.8.8-2Z" />
    </>
  ),
  search: (
    <>
      <circle cx="11" cy="11" r="7" />
      <path d="m20 20-3.5-3.5" />
    </>
  ),
  info: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 8h.01" />
      <path d="M11 12h1v4h1" />
    </>
  ),
  terminal: (
    <>
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <path d="m7 9 3 3-3 3" />
      <path d="M13 15h4" />
    </>
  ),
  refresh: (
    <>
      <path d="M20 4v5h-5" />
      <path d="M4 20v-5h5" />
      <path d="M19.5 9A8.5 8.5 0 0 0 5.2 6.8L4 9" />
      <path d="M4.5 15a8.5 8.5 0 0 0 14.3 2.2L20 15" />
    </>
  ),
};

export interface IconProps {
  name: IconName;
  size?: number;
  className?: string;
  strokeWidth?: number;
  style?: React.CSSProperties;
}

/** Renders a single-line SVG icon. */
export function Icon({ name, size = 15, className, strokeWidth = 1.6, style }: IconProps) {
  return (
    <svg
      className={className}
      style={style}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={strokeWidth}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {PATHS[name]}
    </svg>
  );
}
