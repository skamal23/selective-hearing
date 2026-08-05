import { describe, expect, it } from 'vitest'

import {
  displayedVideoRect,
  formatTime,
  hitTestSpeaker,
  isSpeaking,
  normalizedVideoPoint,
  speakerHitAtPoint,
  speakerFaceCenterAtTime,
  stageForProgress,
  translatedMaskRect,
} from './player'
import type { Speaker } from './types'

const speaker: Speaker = {
  speakerId: 'person-1',
  label: 'Person 1',
  trackId: 'focus-1',
  thumbnailPath: '/tmp/person.jpg',
  activity: [[1, 2], [4, 5]],
  observations: [[1, 0.25, 0.25, 0.5, 0.5]],
}

describe('player geometry', () => {
  it('accounts for letterboxing when mapping the video', () => {
    expect(displayedVideoRect(1000, 1000, 1920, 1080)).toEqual({
      x: 0,
      y: 218.75,
      width: 1000,
      height: 562.5,
    })
  })

  it('selects only a face visible on the current frame', () => {
    expect(
      hitTestSpeaker([speaker], 1.01, 500, 500, 1000, 1000, 1920, 1080, 25),
    ).toBe('person-1')
    expect(
      hitTestSpeaker([speaker], 1.12, 500, 500, 1000, 1000, 1920, 1080, 25),
    ).toBeNull()
  })

  it('returns exact selection geometry inside the displayed video', () => {
    expect(
      speakerHitAtPoint([speaker], 1.01, 500, 500, 1000, 1000, 1920, 1080, 25),
    ).toEqual({
      speakerId: 'person-1',
      normalizedFacePoint: { x: 0.5, y: 0.5 },
      displayedPoint: { x: 500, y: 281.25 },
      videoRect: { x: 0, y: 218.75, width: 1000, height: 562.5 },
    })
  })

  it('does not return geometry for black bars or stale observations', () => {
    expect(
      speakerHitAtPoint([speaker], 1.01, 500, 100, 1000, 1000, 1920, 1080, 25),
    ).toBeNull()
    expect(
      speakerHitAtPoint([speaker], 1.12, 500, 500, 1000, 1000, 1920, 1080, 25),
    ).toBeNull()
  })

  it('normalizes the exact pointer inside a letterboxed video', () => {
    const videoRect = displayedVideoRect(1000, 1000, 1920, 1080)

    expect(normalizedVideoPoint({ x: 500, y: 500 }, videoRect)).toEqual({
      x: 0.5,
      y: 0.5,
    })
    expect(normalizedVideoPoint({ x: 500, y: 100 }, videoRect)).toBeNull()
  })

  it('returns a current normalized face center and rejects stale observations', () => {
    expect(speakerFaceCenterAtTime(speaker, 1.01, 25)).toEqual({ x: 0.5, y: 0.5 })
    expect(speakerFaceCenterAtTime(speaker, 1.12, 25)).toBeNull()
  })

  it('translates a captured full-frame mask with bounded face movement', () => {
    const videoRect = { x: 10, y: 20, width: 1000, height: 500 }

    const translated = translatedMaskRect(
      videoRect,
      { x: 0.5, y: 0.5 },
      { x: 0.58, y: 0.62 },
    )
    expect(translated).toMatchObject({ y: 80, width: 1000, height: 500 })
    expect(translated.x).toBeCloseTo(90)
    expect(
      translatedMaskRect(videoRect, { x: 0.5, y: 0.5 }, { x: 1, y: 0 }),
    ).toEqual({ x: 160, y: -55, width: 1000, height: 500 })
  })
})

describe('player state', () => {
  it('formats media duration without wrapping after an hour', () => {
    expect(formatTime(65)).toBe('1:05')
    expect(formatTime(3661)).toBe('1:01:01')
  })

  it('treats activity boundaries as speaking', () => {
    expect(isSpeaking(speaker.activity, 1)).toBe(true)
    expect(isSpeaking(speaker.activity, 2)).toBe(true)
    expect(isSpeaking(speaker.activity, 3)).toBe(false)
  })

  it('maps pipeline progress onto stable truthful stages', () => {
    expect(stageForProgress(0.01)).toBe(0)
    expect(stageForProgress(0.2)).toBe(2)
    expect(stageForProgress(0.5)).toBe(4)
    expect(stageForProgress(0.99)).toBe(5)
  })
})
