'use client';

import { useEffect, useRef } from 'react';

interface Props {
  src: string;
  poster?: string;
  controls?: boolean;
}

/** Native HTML5 video player used for the visual-forensics panel. */
export function VideoPlayer({ src, poster, controls = true }: Props) {
  const ref = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const onLoaded = () => {
      // Expose the duration so the parent can align the risk timeline.
      node.dataset.duration = String(node.duration || 0);
    };
    node.addEventListener('loadedmetadata', onLoaded);
    return () => node.removeEventListener('loadedmetadata', onLoaded);
  }, [src]);

  return (
    <div className="media-box">
      <video ref={ref} src={src} poster={poster} controls={controls} preload="metadata" />
    </div>
  );
}
