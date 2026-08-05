import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { PersonMaskRequest, PreparedProject } from '../lib/types'
import { PlayerScreen } from './PlayerScreen'

const project: PreparedProject = {
  manifestPath: '/tmp/project/manifest.json',
  rootPath: '/tmp/project',
  sourceVideoPath: '/tmp/project/source.mp4',
  video: { width: 1280, height: 720, frameRate: 30, durationSeconds: 60 },
  tracks: [
    {
      trackId: 'original',
      label: 'Original',
      speakerId: null,
      path: '/tmp/project/original.wav',
    },
    {
      trackId: 'focus-1',
      label: 'Person 1',
      speakerId: 'person-1',
      path: '/tmp/project/focus-1.wav',
    },
  ],
  speakers: [
    {
      speakerId: 'person-1',
      label: 'Person 1',
      trackId: 'focus-1',
      thumbnailPath: null,
      activity: [[2, 20]],
      observations: [[0, 0.25, 0.25, 0.5, 0.5]],
    },
  ],
  transcript: { status: 'missing' },
}

describe('PlayerScreen media playback', () => {
  let play: ReturnType<typeof vi.spyOn>
  let pause: ReturnType<typeof vi.spyOn>

  beforeEach(() => {
    play = vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined)
    pause = vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => undefined)
    vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => undefined)
    window.scrollTo = vi.fn()
    HTMLElement.prototype.scrollTo = vi.fn()
    Element.prototype.scrollIntoView = vi.fn()
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  const renderPlayer = ({
    segmentPerson = vi.fn().mockResolvedValue(null),
    captureFrame = vi.fn().mockResolvedValue('/9j/fixture'),
    preparedProject = project,
  }: {
    segmentPerson?: (request: PersonMaskRequest) => Promise<{ requestId: number, pngBase64: string } | null>
    captureFrame?: (video: HTMLVideoElement) => Promise<string | null>
    preparedProject?: PreparedProject
  } = {}) => render(
    <PlayerScreen
      project={preparedProject}
      mediaUrl={(path) => path ?? ''}
      onBack={vi.fn()}
      onExportAudio={vi.fn()}
      onExportVideo={vi.fn()}
      onExportTranscript={vi.fn()}
      onRetryTranscript={vi.fn()}
      onSegmentPerson={segmentPerson}
      captureFrame={captureFrame}
    />,
  )

  const setVideoSurfaceRect = (container: HTMLElement) => {
    vi.spyOn(
      container.querySelector<HTMLElement>('.video-shell')!,
      'getBoundingClientRect',
    ).mockReturnValue({
      x: 0,
      y: 0,
      top: 0,
      right: 1280,
      bottom: 720,
      left: 0,
      width: 1280,
      height: 720,
      toJSON: () => ({}),
    })
  }

  it('keeps one permanent video surface and preloads every voice', async () => {
    const { container } = renderPlayer()
    const video = container.querySelector('video')!
    const audios = container.querySelectorAll('audio')

    expect(container.querySelectorAll('video')).toHaveLength(1)
    expect(audios).toHaveLength(project.tracks.length)
    expect(video.muted).toBe(true)
    expect(video.getAttribute('src')).toBe('/tmp/project/source.mp4')
    expect(audios[0].getAttribute('src')).toBe('/tmp/project/original.wav')
    expect(audios[1].getAttribute('src')).toBe('/tmp/project/focus-1.wav')

    fireEvent.click(screen.getByRole('button', { name: 'Play' }))

    await vi.waitFor(() => expect(play).toHaveBeenCalledTimes(3))
    expect(play.mock.instances).toContain(video)
    expect(play.mock.instances).toContain(audios[0])
    expect(play.mock.instances).toContain(audios[1])
  })

  it('switches only audio and never reloads or pauses the video', async () => {
    const { container } = renderPlayer()
    const video = container.querySelector('video')!
    const [originalAudio, focusAudio] = [...container.querySelectorAll('audio')]
    let videoTime = 12
    let focusTime = 0
    const setVideoTime = vi.fn((value: number) => { videoTime = value })
    Object.defineProperties(video, {
      paused: { configurable: true, get: () => false },
      currentTime: {
        configurable: true,
        get: () => videoTime,
        set: setVideoTime,
      },
    })
    Object.defineProperties(originalAudio, {
      paused: { configurable: true, get: () => false },
    })
    Object.defineProperties(focusAudio, {
      paused: { configurable: true, get: () => false },
      readyState: { configurable: true, get: () => 4 },
      currentTime: {
        configurable: true,
        get: () => focusTime,
        set: (value: number) => { focusTime = value },
      },
    })
    const source = video.getAttribute('src')
    play.mockClear()
    pause.mockClear()

    fireEvent.click(screen.getAllByRole('button', { name: 'Listen to Person 1' })[0])

    expect(video.getAttribute('src')).toBe(source)
    expect(setVideoTime).not.toHaveBeenCalled()
    expect(play).not.toHaveBeenCalled()
    expect(pause).not.toHaveBeenCalled()
    expect(originalAudio.volume).toBe(0)
    expect(focusAudio.volume).toBe(1)
  })

  it('updates the transport directly from the single media timeline', () => {
    const { container } = renderPlayer()
    const video = container.querySelector('video')!
    Object.defineProperty(video, 'currentTime', {
      configurable: true,
      get: () => 12,
    })

    fireEvent.timeUpdate(video)
    expect(screen.getByText('0:12')).toBeInTheDocument()
  })

  it('does not pause when a video click misses every person', () => {
    const { container } = renderPlayer()
    const video = container.querySelector('video')!
    Object.defineProperty(video, 'paused', { configurable: true, get: () => false })

    fireEvent.pointerDown(container.querySelector('.video-shell')!, {
      clientX: 10,
      clientY: 10,
    })

    expect(pause.mock.instances).not.toContain(video)
  })

  it('responds immediately and adds the exact mask without touching video playback', async () => {
    const segmentPerson = vi.fn().mockResolvedValue({
      requestId: 1,
      pngBase64: 'iVBORw0KGgo=',
    })
    const captureFrame = vi.fn().mockResolvedValue('/9j/fixture')
    const { container } = renderPlayer({ segmentPerson, captureFrame })
    setVideoSurfaceRect(container)
    const video = container.querySelector('video')!
    const source = video.getAttribute('src')
    let videoTime = 0
    const setVideoTime = vi.fn((value: number) => { videoTime = value })
    Object.defineProperty(video, 'currentTime', {
      configurable: true,
      get: () => videoTime,
      set: setVideoTime,
    })
    pause.mockClear()

    fireEvent.pointerDown(container.querySelector('.video-shell')!, {
      clientX: 400,
      clientY: 300,
    })

    expect(container.querySelector('.selection-click-pulse')).toBeInTheDocument()
    expect(video.getAttribute('src')).toBe(source)
    expect(setVideoTime).not.toHaveBeenCalled()
    expect(pause.mock.instances).not.toContain(video)
    await vi.waitFor(() => expect(captureFrame).toHaveBeenCalledWith(video))
    await vi.waitFor(() => expect(segmentPerson).toHaveBeenCalledWith({
      requestId: 1,
      frameBase64: '/9j/fixture',
      faceX: 0.3125,
      faceY: 0.4166666666666667,
    }))
    await vi.waitFor(() => expect(container.querySelector('.person-mask-ripple')).toBeInTheDocument())
    expect(container.querySelector('.person-mask-charge')).toBeInTheDocument()
    expect(container.querySelector('.person-mask-wave-primary')).toBeInTheDocument()
    expect(container.querySelector('.person-mask-wave-secondary')).toBeInTheDocument()
    expect(container.querySelector('.person-mask-refraction')).toBeInTheDocument()
    expect(container.querySelector('.person-mask-edge')).toBeInTheDocument()
  })

  it('moves a resolved mask with the selected face while the video continues', async () => {
    const movingProject: PreparedProject = {
      ...project,
      speakers: [{
        ...project.speakers[0],
        observations: [
          [0, 0.25, 0.25, 0.5, 0.5],
          [0.2, 0.25, 0.35, 0.5, 0.5],
        ],
      }],
    }
    let resolveMask: (value: { requestId: number, pngBase64: string }) => void = () => undefined
    const segmentPerson = vi.fn().mockReturnValue(new Promise((resolve) => {
      resolveMask = resolve
    }))
    const { container } = renderPlayer({ preparedProject: movingProject, segmentPerson })
    setVideoSurfaceRect(container)
    const video = container.querySelector('video')!
    let videoTime = 0
    Object.defineProperty(video, 'currentTime', {
      configurable: true,
      get: () => videoTime,
      set: (value: number) => { videoTime = value },
    })

    fireEvent.pointerDown(container.querySelector('.video-shell')!, {
      clientX: 640,
      clientY: 360,
    })
    await vi.waitFor(() => expect(segmentPerson).toHaveBeenCalledOnce())
    videoTime = 0.2
    resolveMask({ requestId: 1, pngBase64: 'iVBORw0KGgo=' })

    await vi.waitFor(() => expect(container.querySelector('.person-mask-ripple')).toBeInTheDocument())
    expect(
      Number.parseFloat(container.querySelector<HTMLElement>('.person-mask-ripple')!.style.top),
    ).toBeCloseTo(72)
  })

  it('does not paint a mask after playback has moved beyond its captured frame', async () => {
    const laterProject: PreparedProject = {
      ...project,
      speakers: [{
        ...project.speakers[0],
        observations: [
          [0, 0.25, 0.25, 0.5, 0.5],
          [1, 0.25, 0.25, 0.5, 0.5],
        ],
      }],
    }
    let resolveMask: (value: { requestId: number, pngBase64: string }) => void = () => undefined
    const segmentPerson = vi.fn().mockReturnValue(new Promise((resolve) => {
      resolveMask = resolve
    }))
    const { container } = renderPlayer({ preparedProject: laterProject, segmentPerson })
    setVideoSurfaceRect(container)
    const video = container.querySelector('video')!
    let videoTime = 0
    Object.defineProperty(video, 'currentTime', {
      configurable: true,
      get: () => videoTime,
      set: (value: number) => { videoTime = value },
    })

    fireEvent.pointerDown(container.querySelector('.video-shell')!, {
      clientX: 640,
      clientY: 360,
    })
    await vi.waitFor(() => expect(segmentPerson).toHaveBeenCalledOnce())
    videoTime = 1
    await act(async () => {
      resolveMask({ requestId: 1, pngBase64: 'iVBORw0KGgo=' })
      await Promise.resolve()
    })

    expect(container.querySelector('.selection-click-pulse')).toBeInTheDocument()
    expect(container.querySelector('.person-mask-ripple')).not.toBeInTheDocument()
  })

  it('maps the mask to the bordered shell content box without a vertical offset', async () => {
    const segmentPerson = vi.fn().mockResolvedValue({
      requestId: 1,
      pngBase64: 'iVBORw0KGgo=',
    })
    const { container } = renderPlayer({ segmentPerson })
    const surface = container.querySelector<HTMLElement>('.video-shell')!
    vi.spyOn(surface, 'getBoundingClientRect').mockReturnValue({
      x: 0,
      y: 0,
      top: 0,
      right: 1282,
      bottom: 722,
      left: 0,
      width: 1282,
      height: 722,
      toJSON: () => ({}),
    })
    Object.defineProperties(surface, {
      clientLeft: { configurable: true, value: 1 },
      clientTop: { configurable: true, value: 1 },
      clientWidth: { configurable: true, value: 1280 },
      clientHeight: { configurable: true, value: 720 },
    })

    fireEvent.pointerDown(surface, { clientX: 641, clientY: 361 })

    await vi.waitFor(() => expect(container.querySelector('.person-mask-ripple')).toBeInTheDocument())
    const pulse = container.querySelector<HTMLElement>('.selection-click-pulse')!
    const mask = container.querySelector<HTMLElement>('.person-mask-ripple')!
    expect(pulse.style.getPropertyValue('--click-x')).toBe('640px')
    expect(pulse.style.getPropertyValue('--click-y')).toBe('360px')
    expect(mask.style.left).toBe('0px')
    expect(mask.style.top).toBe('0px')
    expect(mask.style.width).toBe('1280px')
    expect(mask.style.height).toBe('720px')
  })

  it('replays click feedback when the same person is selected again', () => {
    const { container } = renderPlayer()
    setVideoSurfaceRect(container)
    const surface = container.querySelector('.video-shell')!

    fireEvent.pointerDown(surface, { clientX: 640, clientY: 360 })
    const first = container.querySelector('.selection-ripple')?.getAttribute('data-generation')
    fireEvent.pointerDown(surface, { clientX: 640, clientY: 360 })
    const second = container.querySelector('.selection-ripple')?.getAttribute('data-generation')

    expect(first).toBe('1')
    expect(second).toBe('2')
  })

  it('keeps transport controls inside the video without a status badge', () => {
    const { container } = renderPlayer()
    const shell = container.querySelector<HTMLElement>('.video-shell')
    const transport = container.querySelector<HTMLElement>('.transport-bar')

    expect(shell).toContainElement(transport)
    expect(screen.queryByText('Ready')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Normal playback speed' })).toBeInTheDocument()
  })

  it('opens transcripts in an independent bottom drawer without replacing the video', async () => {
    const { container } = renderPlayer()
    const video = container.querySelector('video')
    const workspace = container.querySelector('.player-workspace')
    const mediaColumn = container.querySelector('.media-column')
    const videoShell = container.querySelector<HTMLElement>('.video-shell')

    expect(container.querySelector('.speaker-rail')).toBeInTheDocument()
    expect(videoShell).toHaveStyle({ aspectRatio: '1280 / 720' })
    expect(screen.getByRole('region', { name: 'Speaker activity timeline' })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Open conversation transcript' }))
    const transcript = screen.getByRole('complementary', { name: 'Transcript' })
    expect(transcript).toBeInTheDocument()
    expect(workspace).toHaveClass('transcript-visible')
    expect(transcript.parentElement).toHaveClass('transcript-drawer')
    expect(container.querySelector('.speaker-rail')).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'Speaker activity timeline' })).toBeInTheDocument()
    expect(container.querySelector('.media-column')).toBe(mediaColumn)
    expect(container.querySelector('.video-shell')).toBe(videoShell)
    expect(container.querySelector('video')).toBe(video)
    expect(Element.prototype.scrollIntoView).toHaveBeenCalledWith({
      behavior: 'smooth',
      block: 'nearest',
    })

    fireEvent.click(screen.getByRole('button', { name: 'Collapse speaker activity' }))
    await vi.waitFor(() => {
      expect(screen.queryByRole('region', { name: 'Speaker activity timeline' })).not.toBeInTheDocument()
    })
    expect(screen.getByRole('complementary', { name: 'Transcript' })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Expand speaker activity' }))
    expect(screen.getByRole('region', { name: 'Speaker activity timeline' })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Close transcript' }))
    await vi.waitFor(() => {
      expect(screen.queryByRole('complementary', { name: 'Transcript' })).not.toBeInTheDocument()
    })
    expect(workspace).not.toHaveClass('transcript-visible')
    expect(container.querySelector('.speaker-rail')).toBeInTheDocument()
    expect(container.querySelector('.media-column')).toBe(mediaColumn)
    expect(container.querySelector('.video-shell')).toBe(videoShell)
    expect(container.querySelector('video')).toBe(video)
    expect(screen.getByRole('button', { name: 'Expand transcript' })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Open Person 1 transcript' }))
    expect(screen.getByRole('complementary', { name: 'Transcript' })).toBeInTheDocument()
    expect(container.querySelector('video')).toBe(video)
  })

  it('keeps transcript controls separate from voice selection', () => {
    renderPlayer()

    fireEvent.click(screen.getByRole('button', { name: 'Open Person 1 transcript' }))

    expect(screen.getByRole('button', { name: 'Listen to original audio' })).toHaveClass('selected')
    expect(screen.getAllByRole('button', { name: 'Listen to Person 1' })[0]).not.toHaveClass('selected')
  })
})
