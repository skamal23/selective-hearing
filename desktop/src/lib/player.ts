import type { Speaker, TimeRange } from './types'

export interface PixelRect {
  x: number
  y: number
  width: number
  height: number
}

export interface PixelPoint {
  x: number
  y: number
}

export interface SpeakerHit {
  speakerId: string
  normalizedFacePoint: PixelPoint
  displayedPoint: PixelPoint
  videoRect: PixelRect
}

const MAX_MASK_TRANSLATION_RATIO = 0.15

export function displayedVideoRect(
  containerWidth: number,
  containerHeight: number,
  videoWidth: number,
  videoHeight: number,
): PixelRect {
  if (Math.min(containerWidth, containerHeight, videoWidth, videoHeight) <= 0) {
    return { x: 0, y: 0, width: 0, height: 0 }
  }
  const widthScale = containerWidth / videoWidth
  const heightScale = containerHeight / videoHeight
  const scale = Math.min(widthScale, heightScale)
  const width = widthScale <= heightScale ? containerWidth : videoWidth * scale
  const height = heightScale <= widthScale ? containerHeight : videoHeight * scale
  return {
    x: (containerWidth - width) / 2,
    y: (containerHeight - height) / 2,
    width,
    height,
  }
}

export function hitTestSpeaker(
  speakers: Speaker[],
  timeSeconds: number,
  x: number,
  y: number,
  containerWidth: number,
  containerHeight: number,
  videoWidth: number,
  videoHeight: number,
  frameRate: number,
): string | null {
  return speakerHitAtPoint(
    speakers,
    timeSeconds,
    x,
    y,
    containerWidth,
    containerHeight,
    videoWidth,
    videoHeight,
    frameRate,
  )?.speakerId ?? null
}

export function speakerHitAtPoint(
  speakers: Speaker[],
  timeSeconds: number,
  x: number,
  y: number,
  containerWidth: number,
  containerHeight: number,
  videoWidth: number,
  videoHeight: number,
  frameRate: number,
): SpeakerHit | null {
  const video = displayedVideoRect(
    containerWidth,
    containerHeight,
    videoWidth,
    videoHeight,
  )
  const tolerance = Math.max(0.021, 0.55 / Math.max(frameRate, 1))
  for (const speaker of [...speakers].reverse()) {
    const observation = nearestObservation(speaker.observations, timeSeconds)
    if (!observation || Math.abs(observation[0] - timeSeconds) > tolerance) continue
    const [, boxX, boxY, boxWidth, boxHeight] = observation
    const left = video.x + boxX * video.width
    const top = video.y + boxY * video.height
    const right = left + boxWidth * video.width
    const bottom = top + boxHeight * video.height
    if (x >= left && x <= right && y >= top && y <= bottom) {
      return {
        speakerId: speaker.speakerId,
        normalizedFacePoint: {
          x: boxX + boxWidth / 2,
          y: boxY + boxHeight / 2,
        },
        displayedPoint: {
          x: x - video.x,
          y: y - video.y,
        },
        videoRect: video,
      }
    }
  }
  return null
}

export function normalizedVideoPoint(
  point: PixelPoint,
  videoRect: PixelRect,
): PixelPoint | null {
  if (videoRect.width <= 0 || videoRect.height <= 0) return null
  const x = (point.x - videoRect.x) / videoRect.width
  const y = (point.y - videoRect.y) / videoRect.height
  if (x < 0 || x > 1 || y < 0 || y > 1) return null
  return { x, y }
}

export function speakerFaceCenterAtTime(
  speaker: Speaker,
  timeSeconds: number,
  frameRate: number,
): PixelPoint | null {
  const observation = nearestObservation(speaker.observations, timeSeconds)
  const tolerance = Math.max(0.021, 0.55 / Math.max(frameRate, 1))
  if (!observation || Math.abs(observation[0] - timeSeconds) > tolerance) return null
  const [, x, y, width, height] = observation
  return { x: x + width / 2, y: y + height / 2 }
}

export function translatedMaskRect(
  videoRect: PixelRect,
  capturedFace: PixelPoint,
  currentFace: PixelPoint,
): PixelRect {
  const maximumX = videoRect.width * MAX_MASK_TRANSLATION_RATIO
  const maximumY = videoRect.height * MAX_MASK_TRANSLATION_RATIO
  const movementX = Math.max(
    -maximumX,
    Math.min(maximumX, (currentFace.x - capturedFace.x) * videoRect.width),
  )
  const movementY = Math.max(
    -maximumY,
    Math.min(maximumY, (currentFace.y - capturedFace.y) * videoRect.height),
  )
  return {
    x: videoRect.x + movementX,
    y: videoRect.y + movementY,
    width: videoRect.width,
    height: videoRect.height,
  }
}

function nearestObservation(
  observations: Speaker['observations'],
  timeSeconds: number,
): Speaker['observations'][number] | null {
  if (observations.length === 0) return null
  let low = 0
  let high = observations.length - 1
  while (low < high) {
    const middle = Math.floor((low + high) / 2)
    if (observations[middle][0] < timeSeconds) low = middle + 1
    else high = middle
  }
  const right = observations[low]
  const left = low > 0 ? observations[low - 1] : null
  if (!left) return right
  return Math.abs(left[0] - timeSeconds) <= Math.abs(right[0] - timeSeconds)
    ? left
    : right
}

export function isSpeaking(ranges: TimeRange[], timeSeconds: number): boolean {
  let low = 0
  let high = ranges.length - 1
  while (low <= high) {
    const middle = Math.floor((low + high) / 2)
    const [start, end] = ranges[middle]
    if (timeSeconds < start) high = middle - 1
    else if (timeSeconds > end) low = middle + 1
    else return true
  }
  return false
}

export function formatTime(seconds: number): string {
  const total = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0))
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  const remainder = total % 60
  return hours > 0
    ? `${hours}:${minutes.toString().padStart(2, '0')}:${remainder.toString().padStart(2, '0')}`
    : `${minutes}:${remainder.toString().padStart(2, '0')}`
}

const STAGE_ENDS = [0.02, 0.06, 0.38, 0.43, 0.64, 1]

export function stageForProgress(progress: number): number {
  const normalized = Math.max(0, Math.min(progress, 1))
  const index = STAGE_ENDS.findIndex((end) => normalized <= end)
  return index === -1 ? STAGE_ENDS.length - 1 : index
}
