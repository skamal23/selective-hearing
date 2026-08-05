import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { Speaker, TranscriptDocument, TranscriptState } from '../lib/types'
import { TranscriptPanel } from './TranscriptPanel'

const speakers: Speaker[] = [
  {
    speakerId: 'person-1',
    label: 'Person 1',
    trackId: 'focus-1',
    thumbnailPath: '/person-1.jpg',
    activity: [[0, 3]],
    observations: [],
  },
  {
    speakerId: 'person-2',
    label: 'Person 2',
    trackId: 'focus-2',
    thumbnailPath: '/person-2.jpg',
    activity: [[4, 8]],
    observations: [],
  },
]

const document: TranscriptDocument = {
  schemaVersion: 1,
  engine: 'FluidAudio',
  engineVersion: 'revision',
  model: 'parakeet-v3',
  durationSeconds: 10,
  processingSeconds: 0.5,
  words: [
    { text: 'Hello', startSeconds: 1, endSeconds: 1.4, confidence: 0.95, speakerId: 'person-1' },
    { text: 'there.', startSeconds: 1.4, endSeconds: 1.9, confidence: 0.94, speakerId: 'person-1' },
    { text: 'Welcome', startSeconds: 5, endSeconds: 5.5, confidence: 0.93, speakerId: 'person-2' },
    { text: 'back.', startSeconds: 5.5, endSeconds: 6, confidence: 0.92, speakerId: 'person-2' },
  ],
  cues: [
    {
      cueId: 'cue-1',
      speakerId: 'person-1',
      startSeconds: 1,
      endSeconds: 1.9,
      text: 'Hello there.',
      wordIndices: [0, 1],
    },
    {
      cueId: 'cue-2',
      speakerId: 'person-2',
      startSeconds: 5,
      endSeconds: 6,
      text: 'Welcome back.',
      wordIndices: [2, 3],
    },
  ],
}

const ready: TranscriptState = { status: 'ready', document }

function renderPanel(overrides: Partial<React.ComponentProps<typeof TranscriptPanel>> = {}) {
  const props: React.ComponentProps<typeof TranscriptPanel> = {
    transcript: ready,
    speakers,
    currentTime: 1.2,
    focusedSpeakerId: null,
    mediaUrl: (path) => path ?? '',
    onClose: vi.fn(),
    onSeek: vi.fn(),
    onRetry: vi.fn(),
    onExport: vi.fn(),
    ...overrides,
  }
  return { ...render(<TranscriptPanel {...props} />), props }
}

describe('TranscriptPanel', () => {
  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn()
    HTMLElement.prototype.scrollTo = vi.fn()
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  it('follows playback at cue and word level and seeks from a cue', () => {
    const { container, props } = renderPanel()

    expect(screen.getByText('Hello there.').closest('button')).toHaveClass('active')
    expect(container.querySelector('.transcript-word.active')).toHaveTextContent('Hello')
    fireEvent.click(screen.getByText('Welcome back.').closest('button')!)
    expect(props.onSeek).toHaveBeenCalledWith(5)
  })

  it('keeps automatic following inside the cue scroller', () => {
    renderPanel({ currentTime: 5.2 })

    expect(HTMLElement.prototype.scrollTo).toHaveBeenCalled()
    expect(Element.prototype.scrollIntoView).not.toHaveBeenCalled()
  })

  it('opens in a person scope and can return to the whole conversation', () => {
    renderPanel({ focusedSpeakerId: 'person-2' })

    expect(screen.queryByText('Hello there.')).not.toBeInTheDocument()
    expect(screen.getByText('Welcome back.')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Entire conversation' }))
    expect(screen.getByText('Hello there.')).toBeInTheDocument()
  })

  it('searches transcript text and restores live follow after manual navigation', () => {
    renderPanel()

    fireEvent.change(screen.getByRole('searchbox', { name: 'Search transcript' }), {
      target: { value: 'welcome' },
    })
    expect(screen.queryByText('Hello there.')).not.toBeInTheDocument()
    expect(screen.getByText('Welcome back.')).toBeInTheDocument()

    fireEvent.wheel(screen.getByLabelText('Transcript cues'))
    expect(screen.getByRole('button', { name: 'Resume following playback' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Resume following playback' }))
    expect(screen.queryByRole('button', { name: 'Resume following playback' })).not.toBeInTheDocument()
  })

  it('exports the active scope in all useful formats', () => {
    const { props } = renderPanel({ focusedSpeakerId: 'person-1' })

    fireEvent.click(screen.getByRole('button', { name: 'Download transcript' }))
    fireEvent.click(screen.getByRole('button', { name: 'Plain text' }))
    expect(props.onExport).toHaveBeenCalledWith('txt', speakers[0])

    fireEvent.click(screen.getByRole('button', { name: 'Download transcript' }))
    fireEvent.click(screen.getByRole('button', { name: 'WebVTT captions' }))
    expect(props.onExport).toHaveBeenCalledWith('vtt', speakers[0])

    fireEvent.click(screen.getByRole('button', { name: 'Download transcript' }))
    fireEvent.click(screen.getByRole('button', { name: 'Transcript JSON' }))
    expect(props.onExport).toHaveBeenCalledWith('json', speakers[0])
  })

  it('keeps preparation and failure states useful without blocking playback', () => {
    const { rerender, props } = renderPanel({
      transcript: {
        status: 'preparing',
        value: 0.35,
        message: 'Transcribing locally',
      },
    })

    expect(screen.getByText('Transcribing locally')).toBeInTheDocument()
    expect(screen.getByText('The video is ready while this finishes.')).toBeInTheDocument()

    rerender(
      <TranscriptPanel
        {...props}
        transcript={{ status: 'error', message: 'Model could not load' }}
      />,
    )
    expect(screen.getByText('Model could not load')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Try transcription again' }))
    expect(props.onRetry).toHaveBeenCalledOnce()
  })
})
