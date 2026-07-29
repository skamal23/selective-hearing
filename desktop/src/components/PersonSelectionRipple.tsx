import type { CSSProperties } from 'react'

import type { PixelRect } from '../lib/player'

export interface RippleSelection {
  generation: number
  speakerId: string
  timestamp: number
  clickX: number
  clickY: number
  faceX: number
  faceY: number
  videoRect: PixelRect
}

interface PersonSelectionRippleProps {
  selection: RippleSelection
  maskDataUrl: string | null
}

type RippleStyle = CSSProperties & Record<`--${string}`, string | number>

export const LIQUID_RIPPLE_LIFETIME_MS = 800

export function PersonSelectionRipple({
  selection,
  maskDataUrl,
}: PersonSelectionRippleProps) {
  const localX = selection.clickX - selection.videoRect.x
  const localY = selection.clickY - selection.videoRect.y
  const farthestCorner = Math.max(
    Math.hypot(localX, localY),
    Math.hypot(selection.videoRect.width - localX, localY),
    Math.hypot(localX, selection.videoRect.height - localY),
    Math.hypot(selection.videoRect.width - localX, selection.videoRect.height - localY),
  )
  const pulseStyle: RippleStyle = {
    '--click-x': `${selection.clickX}px`,
    '--click-y': `${selection.clickY}px`,
  }
  const maskStyle: RippleStyle | undefined = maskDataUrl ? {
    left: selection.videoRect.x,
    top: selection.videoRect.y,
    width: selection.videoRect.width,
    height: selection.videoRect.height,
    '--mask-image': `url("${maskDataUrl}")`,
    '--mask-x': `${localX}px`,
    '--mask-y': `${localY}px`,
    '--primary-wave-reach': Math.max(1, (farthestCorner * 2) / 52),
    '--secondary-wave-reach': Math.max(1, (farthestCorner * 2) / 84),
  } : undefined

  return (
    <div
      className="selection-ripple"
      data-generation={selection.generation}
      aria-hidden="true"
    >
      <span className="selection-click-pulse" style={pulseStyle}>
        <span className="selection-click-core" />
        <span className="selection-click-ring" />
      </span>
      {maskStyle && (
        <span className="person-mask-ripple" style={maskStyle}>
          <span className="person-mask-charge" />
          <span className="person-mask-wave person-mask-wave-primary" />
          <span className="person-mask-wave person-mask-wave-secondary" />
          <span className="person-mask-refraction" />
          <span className="person-mask-edge" />
        </span>
      )}
    </div>
  )
}
