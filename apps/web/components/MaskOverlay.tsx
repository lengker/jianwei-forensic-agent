'use client';

import { useEffect, useRef } from 'react';

interface Props {
  src: string;
  maskSrc?: string | null;
  alt?: string;
  objectUrl?: string | null;
}

/**
 * Overlays a tampering mask on top of the original media.
 * Falls back to a plain image when no mask is available.
 */
export function MaskOverlay({ src, maskSrc, alt = '原始图像', objectUrl }: Props) {
  const maskRef = useRef<HTMLImageElement | null>(null);

  useEffect(() => {
    const img = maskRef.current;
    if (!img || !maskSrc) return;
    // Align the mask with the displayed image using object-fit math.
    const sync = () => {
      const host = img.parentElement;
      if (!host) return;
      const hostRect = host.getBoundingClientRect();
      const imgRect = img.getBoundingClientRect();
      if (!hostRect.width || !imgRect.width) return;
      const scale = imgRect.width / hostRect.width;
      img.style.transformOrigin = 'top left';
      img.style.transform = `scale(${1 / Math.max(scale, 0.0001)})`;
      img.style.width = `${hostRect.width * scale}px`;
      img.style.height = `${hostRect.height * scale}px`;
    };
    sync();
    window.addEventListener('resize', sync);
    return () => window.removeEventListener('resize', sync);
  }, [maskSrc]);

  if (!objectUrl) {
    return (
      <div className="media-box">
        <img src={src} alt={alt} />
      </div>
    );
  }

  return (
    <div className="media-box">
      <div className="overlay-stack">
        <img src={objectUrl} alt={alt} />
        {maskSrc && <img ref={maskRef} className="overlay-mask" src={maskSrc} alt="篡改区域掩码" />}
      </div>
    </div>
  );
}
