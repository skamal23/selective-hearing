import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import App from './App'
import type { Backend } from './lib/backend'
import { previewBackend, previewProject } from './lib/preview'
import type { PreparedProject } from './lib/types'

const recent = {
  manifestPath: previewProject.manifestPath,
  title: 'Studio Conversation',
  durationSeconds: previewProject.video.durationSeconds,
  voiceCount: previewProject.speakers.length,
  thumbnailPath: previewProject.speakers[0]?.thumbnailPath ?? null,
  modifiedNs: 1,
}

function testBackend(): Backend {
  const noopSubscription = async () => () => undefined
  return {
    chooseVideo: async () => null,
    probeVideo: vi.fn(),
    listRecentProjects: vi.fn().mockResolvedValue([recent]),
    loadProject: vi.fn().mockResolvedValue(previewProject),
    startProcessing: vi.fn(),
    cancelProcessing: vi.fn(),
    onProgress: noopSubscription,
    onComplete: noopSubscription,
    onError: noopSubscription,
    startTranscription: vi.fn().mockResolvedValue(undefined),
    onTranscriptProgress: noopSubscription,
    onTranscriptReady: noopSubscription,
    onTranscriptError: noopSubscription,
    onFileDrop: noopSubscription,
    exportAudio: vi.fn(),
    exportVideo: vi.fn(),
    exportTranscript: vi.fn(),
    segmentPerson: vi.fn().mockResolvedValue(null),
    mediaUrl: (path) => path ?? '',
  }
}

describe('recent project opening', () => {
  it('warms the recent project once and reuses it when opened', async () => {
    const backend = testBackend()
    const projectWithoutTranscript: PreparedProject = {
      ...previewProject,
      transcript: { status: 'missing' },
    }
    let finishLoading: (project: PreparedProject) => void = () => undefined
    const pendingProject = new Promise<PreparedProject>((resolve) => {
      finishLoading = resolve
    })
    vi.mocked(backend.loadProject).mockReturnValue(pendingProject)
    render(<App backend={backend} />)

    const card = await screen.findByRole('button', { name: /Studio Conversation/ })
    await vi.waitFor(() => expect(backend.loadProject).toHaveBeenCalledOnce())

    fireEvent.click(card)

    expect(await screen.findByLabelText('Loading Studio Conversation')).toBeInTheDocument()
    finishLoading(projectWithoutTranscript)
    expect(await screen.findByRole('button', { name: 'Listen to original audio' })).toBeInTheDocument()
    expect(backend.loadProject).toHaveBeenCalledOnce()
    await vi.waitFor(() => expect(backend.startTranscription).toHaveBeenCalledWith(
      previewProject.manifestPath,
    ))
  })

  it('keeps exact person segmentation optional in browser preview', async () => {
    await expect(previewBackend.segmentPerson({
      requestId: 1,
      frameBase64: '/9j/fixture',
      faceX: 0.5,
      faceY: 0.5,
    })).resolves.toBeNull()
  })
})
